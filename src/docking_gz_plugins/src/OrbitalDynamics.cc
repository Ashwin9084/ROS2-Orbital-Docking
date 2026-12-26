// OrbitalDynamics: a Gazebo Harmonic system plugin that makes the world frame behave like the
// target's LVLH (Hill) frame, exactly as mj_docking.py does inside MuJoCo's integrator.
//
// Gazebo integrates as if its world frame were inertial. LVLH turns once per orbit, so every
// physics step we add, on the chaser's link:
//   translation: Clohessy-Wiltshire terms  a = [3n^2 x + 2n vy, -2n vx, -n^2 z]   (world = LVLH)
//   rotation:    the frame-rotation torque, so the attitude follows the inertial Euler equations
// plus the last commanded thrust and torque (chaser BODY frame), received on a Gazebo topic and
// held until the next command (thrusters and wheels turn with the body).
//
// SDF parameters (inside <plugin>):
//   <link_name>body</link_name>        the chaser link to push
//   <altitude_m>400000</altitude_m>    circular orbit altitude -> mean motion n
//   <cmd_topic>/chaser/cmd</cmd_topic> gz.msgs.Wrench topic with the body-frame command
//   <reset_topic>/chaser/reset</reset_topic>  gz.msgs.Pose: teleport the chaser there, at rest,
//                                            and clear the held command (episode resets)

#include <cmath>
#include <mutex>
#include <string>

#include <gz/msgs/pose.pb.h>
#include <gz/msgs/wrench.pb.h>
#include <gz/msgs/Utility.hh>
#include <gz/math/Vector3.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/components/AngularVelocityCmd.hh>
#include <gz/sim/components/Inertial.hh>
#include <gz/sim/components/LinearVelocityCmd.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/transport/Node.hh>

namespace docking
{
using gz::math::Vector3d;

class OrbitalDynamics : public gz::sim::System,
                        public gz::sim::ISystemConfigure,
                        public gz::sim::ISystemPreUpdate
{
public:
  // Called once, when the model carrying this plugin is loaded.
  void Configure(const gz::sim::Entity &entity,
                 const std::shared_ptr<const sdf::Element> &sdf,
                 gz::sim::EntityComponentManager &ecm,
                 gz::sim::EventManager &) override
  {
    gz::sim::Model model(entity);
    model_ = model;
    const auto linkName = sdf->Get<std::string>("link_name", "body").first;
    link_ = gz::sim::Link(model.LinkByName(ecm, linkName));
    if (!link_.Valid(ecm)) {
      gzerr << "OrbitalDynamics: no link named [" << linkName << "]\n";
      return;
    }
    link_.EnableVelocityChecks(ecm, true);   // makes Gazebo compute WorldLinearVelocity etc.

    const double mu = 3.986004418e14, rEarth = 6378137.0;
    const double alt = sdf->Get<double>("altitude_m", 400e3).first;
    n_ = std::sqrt(mu / std::pow(rEarth + alt, 3));

    // mass and principal inertia from the link's <inertial>, so the SDF is the single source
    const auto inertial = ecm.Component<gz::sim::components::Inertial>(link_.Entity());
    if (inertial) {
      mass_ = inertial->Data().MassMatrix().Mass();
      const auto I = inertial->Data().MassMatrix().DiagonalMoments();
      inertia_ = Vector3d(I.X(), I.Y(), I.Z());
    }

    const auto topic = sdf->Get<std::string>("cmd_topic", "/chaser/cmd").first;
    node_.Subscribe(topic, &OrbitalDynamics::OnCmd, this);
    const auto resetTopic = sdf->Get<std::string>("reset_topic", "/chaser/reset").first;
    node_.Subscribe(resetTopic, &OrbitalDynamics::OnReset, this);
    gzmsg << "OrbitalDynamics: n = " << n_ << " rad/s, mass = " << mass_
          << " kg, commands on [" << topic << "]\n";
    ready_ = true;
  }

  // Called every physics step, before Gazebo integrates it.
  void PreUpdate(const gz::sim::UpdateInfo &info,
                 gz::sim::EntityComponentManager &ecm) override
  {
    if (!ready_) return;
    if (clearVelCmd_) {                         // the "set velocity" commands persist until removed:
      ecm.RemoveComponent<gz::sim::components::LinearVelocityCmd>(link_.Entity());   // drop them
      ecm.RemoveComponent<gz::sim::components::AngularVelocityCmd>(link_.Entity());  // one step on
      clearVelCmd_ = false;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (resetPending_) {                      // teleport, at rest; skip forces this step
        model_.SetWorldPoseCmd(ecm, resetPose_);
        link_.SetLinearVelocity(ecm, Vector3d::Zero);
        link_.SetAngularVelocity(ecm, Vector3d::Zero);
        resetPending_ = false;
        clearVelCmd_ = true;
        return;
      }
    }
    if (info.paused) return;
    const auto pose = link_.WorldPose(ecm);
    const auto v = link_.WorldLinearVelocity(ecm);
    const auto wWorld = link_.WorldAngularVelocity(ecm);
    if (!pose || !v || !wWorld) return;        // first step: velocities not computed yet

    const auto &q = pose->Rot();               // body -> world (= LVLH)
    const auto &p = pose->Pos();
    const double n = n_;

    // Clohessy-Wiltshire acceleration, LVLH axes: x radial, y along-track, z cross-track
    const Vector3d aCw(3 * n * n * p.X() + 2 * n * v->Y(),
                       -2 * n * v->X(),
                       -n * n * p.Z());

    Vector3d fBody, tBody;
    {
      std::lock_guard<std::mutex> lock(mutex_);   // the command arrives on another thread
      fBody = fBody_;
      tBody = tBody_;
    }

    // frame-rotation torque (body frame), same formula as LVLHDocking._rotating_frame_torque:
    // tau = -(w x I b) - (b x I w) - (b x I b) + I (w x b),  b = R^T [0, 0, n]
    const Vector3d w = q.RotateVectorReverse(*wWorld);          // body-frame rate (LVLH-relative)
    const Vector3d b = q.RotateVectorReverse(Vector3d(0, 0, n));
    const Vector3d Iw = inertia_ * w, Ib = inertia_ * b;         // element-wise: principal axes
    const Vector3d tFrame = -w.Cross(Ib) - b.Cross(Iw) - b.Cross(Ib) + inertia_ * w.Cross(b);

    const Vector3d force = mass_ * aCw + q.RotateVector(fBody);  // world frame
    const Vector3d torque = q.RotateVector(tBody + tFrame);      // world frame
    link_.AddWorldWrench(ecm, force, torque);                    // applied for this step only
  }

private:
  void OnCmd(const gz::msgs::Wrench &msg)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    fBody_ = Vector3d(msg.force().x(), msg.force().y(), msg.force().z());
    tBody_ = Vector3d(msg.torque().x(), msg.torque().y(), msg.torque().z());
  }

  void OnReset(const gz::msgs::Pose &msg)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    resetPose_ = gz::msgs::Convert(msg);
    fBody_ = tBody_ = Vector3d::Zero;           // a new episode starts with no command
    resetPending_ = true;
  }

  gz::sim::Model model_{gz::sim::kNullEntity};
  gz::sim::Link link_;
  gz::transport::Node node_;
  std::mutex mutex_;
  Vector3d fBody_{0, 0, 0}, tBody_{0, 0, 0};
  Vector3d inertia_{1, 1, 1};
  double mass_{1.0};
  double n_{0.0};
  bool ready_{false};
  bool resetPending_{false};
  bool clearVelCmd_{false};
  gz::math::Pose3d resetPose_;
};
}  // namespace docking

GZ_ADD_PLUGIN(docking::OrbitalDynamics, gz::sim::System,
              docking::OrbitalDynamics::ISystemConfigure,
              docking::OrbitalDynamics::ISystemPreUpdate)

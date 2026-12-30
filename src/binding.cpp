// Small native adapter; vehicle equations live in pinned OCD plus the exported suspension patch.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include <cmath>
#include <type_traits>
#include <variant>
#include "ocd_drivetrain_rwd_lsd_cpp/drivetrain_rwd_lsd_model.hpp"
#include "ocd_steering_actuator_pt1_cpp/steering_actuator_pt1_model.hpp"
#include "ocd_vehicle_dynamics_double_track_cpp/vehicle_dynamics_model.hpp"
#include "ocd_tire_models_cpp/mf_52.hpp"
#include "ocd_aerodynamics_models_cpp/ride_height.hpp"
#include "ocd_vehicle_model_cpp/vehicle_model.hpp"
namespace py = pybind11;
using Veh = tam::ocd::VehicleModel<tam::ocd::drivetrain::DrivetrainModel_RWD_LSD,
  tam::ocd::steering_actuator::PT1SteeringActuatorModel,
  tam::ocd::vehicle_dynamics::VehicleDynamicsDoubleTrackModel<
    tam::ocd::tire_models::MF52, tam::ocd::aerodynamics::RideHeightAerodynamicsModel>>;
// VehicleModel keeps its drivetrain model protected (in this OCD base class) and has no getter
// for it. A member pointer formed inside a derived helper reads it without a vendor change.
using Drivetrain = tam::ocd::drivetrain::DrivetrainModel_RWD_LSD;
struct DrivetrainAccess : auxiliary::conditional_compilation::DtHelperVehicleModel<
  Drivetrain, tam::ocd::steering_actuator::PT1SteeringActuatorModel,
  Drivetrain::AuxiliaryInputType> {
  static Drivetrain const & of(Veh const & v) { return v.*&DrivetrainAccess::drivetrain_model_; }
};
struct Car {
  Veh v;
  void set_parameters(py::dict values) {
    auto pm = v.get_param_manager();
    for (auto item : values) {
      auto key = py::cast<std::string>(item.first);
      if (py::isinstance<py::list>(item.second))
        pm->set_value(key, py::cast<std::vector<double>>(item.second));
      else pm->set_value(key, py::cast<double>(item.second));
    }
  }
  py::dict state() const {
    auto out = v.get_vehicle_model_output();
    auto d = out.vehicle_dynamics_output;
    py::dict r;
    r["x"] = d.position_m.x; r["y"] = d.position_m.y;
    r["yaw"] = d.orientation_rad.z;
    r["vx"] = d.velocity_mps.x; r["vy"] = d.velocity_mps.y;
    r["yaw_rate"] = d.angular_velocity_radps.z;
    r["steer_actual"] = v.get_steering_actuator_feedback().steering_angle_rad;
    r["slip_rl"] = d.tire_longitudinal_slip_per_wheel.rear_left;
    r["slip_rr"] = d.tire_longitudinal_slip_per_wheel.rear_right;
    return r;
  }
  // Every OCD debug-log signal (state vector, intermediate results, aero) by name.
  std::vector<std::string> signal_names() const {
    std::vector<std::string> names;
    for (auto const & [name, value] : v.get_logger()->get_data()) names.push_back(name);
    return names;
  }
  std::vector<double> signals(std::vector<std::string> const & names) const {
    auto const & data = v.get_logger()->get_data();
    std::vector<double> out;
    for (auto const & name : names) {
      auto it = data.find(name);
      if (it == data.end()) throw std::invalid_argument("unknown OCD signal: " + name);
      out.push_back(std::visit([](auto x) { return static_cast<double>(x); }, it->second));
    }
    return out;
  }
  // Rear-axle speed [rad/s]: the same double as signal 'drivetrain/x_vec/omega_rear_axle_radps'
  // (that log entry points at this state element). The engine powertrain reads it every 2 ms
  // step; signals() rebuilds the whole ~220-signal log map per call (~18 us), this does not.
  double rear_axle_omega() const {
    return DrivetrainAccess::of(v).get_x_vec()[
      tam::ocd::drivetrain::rwd_lsd::States::omega_rear_axle_radps];
  }
  // Road height under each wheel [FL, FR, RL, RR] (z up, needs patches/0002) and a force and
  // torque on the body (vehicle frame). Held until changed; reset() clears them. Post-rig input.
  // Wind and the friction scales lambda_mue are reset to their defaults (0 and 1).
  void set_external(std::array<double, 4> road_m, std::array<double, 3> force_N,
                    std::array<double, 3> torque_Nm) {
    bool ok = true;
    for (double x : road_m) ok = ok && std::isfinite(x);
    for (double x : force_N) ok = ok && std::isfinite(x);
    for (double x : torque_Nm) ok = ok && std::isfinite(x);
    if (!ok) throw std::invalid_argument("external inputs must be finite");
    tam::ocd::types::ExternalInfluences e{};
    e.z_height_road_m = {road_m[0], road_m[1], road_m[2], road_m[3]};
    e.external_force_N = {force_N[0], force_N[1], force_N[2]};
    e.external_torque_Nm = {torque_Nm[0], torque_Nm[1], torque_Nm[2]};
    v.set_external_influences(e);
  }
  py::dict step(double steering, double torque, double brake, int steps) {
    return step_wheels(steering, torque, {brake, brake, brake, brake}, 0., steps);
  }
  // Per-wheel brake torques [FL, FR, RL, RR] and engine inertia reflected to the rear axle.
  py::dict step_wheels(double steering, double torque, std::array<double, 4> brakes,
                       double engine_inertia, int steps) {
    bool ok = std::isfinite(steering) && std::isfinite(torque) && std::isfinite(engine_inertia) &&
              engine_inertia >= 0.;
    for (double b : brakes) ok = ok && std::isfinite(b) && b >= 0.;
    if (!ok) throw std::invalid_argument("commands must be finite and brake torque nonnegative");
    if (steps < 1 || steps > 10000) throw std::invalid_argument("steps out of range");
    tam::ocd::drivetrain::DrivetrainModel_RWD_LSD::DriverInputType d{};
    d.transmission_output_torque_Nm = torque;
    d.current_engine_inertia_at_wheels_kgm2 = engine_inertia;
    d.brake_torque_per_wheel_Nm = {brakes[0], brakes[1], brakes[2], brakes[3]};
    tam::ocd::steering_actuator::PT1::DriverInput s{};
    s.steering_angle_rad = steering;
    v.set_drivetrain_input(d); v.set_steering_input(s);
    for (int i=0; i<steps; ++i) v.step();
    return state();
  }
};
PYBIND11_MODULE(ocd_native, m) {
  py::class_<Car>(m, "Car").def(py::init<>())
    .def("set_parameters", &Car::set_parameters)
    .def("reset", [](Car &c){c.v.reset();})
    .def("state", &Car::state)
    .def("step", &Car::step, py::arg("steering"), py::arg("torque"),
         py::arg("brake")=0., py::arg("steps")=1)
    .def("step_wheels", &Car::step_wheels, py::arg("steering"), py::arg("torque"),
         py::arg("brakes"), py::arg("engine_inertia")=0., py::arg("steps")=1)
    .def("set_external", &Car::set_external, py::arg("road_m"),
         py::arg("force_N") = std::array<double, 3>{0., 0., 0.},
         py::arg("torque_Nm") = std::array<double, 3>{0., 0., 0.})
    .def("signal_names", &Car::signal_names)
    .def("signals", &Car::signals, py::arg("names"))
    .def("rear_axle_omega", &Car::rear_axle_omega);
}

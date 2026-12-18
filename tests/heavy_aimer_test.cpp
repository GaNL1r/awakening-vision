#include "tasks/auto_aim/armor_control/heavy_aimer.hpp"
#include "angles.h"
#include "tasks/auto_aim/armor_track/armor_target.hpp"
#include "tasks/base/ballistic_trajectory.hpp"
#include "utils/utils.hpp"
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

using namespace awakening;
using namespace awakening::auto_aim;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error("TEST FAILED: " + message);
    }
}

YAML::Node make_config(bool center_only = false) {
    YAML::Node c;
    c["enable"] = true;
    c["strategy"] = center_only ? "center_only" : "single_or_center";
    c["center_z_mode"] = "auto";
    c["prediction_delay"] = 0.0;
    c["center_fire_delay"] = 0.0;
    c["fire_delay_spread"] = 0.0;
    c["fire_gate_enable"] = false;
    c["cmd_lpf_tau_s"] = 0.0;
    c["cmd_deadband_deg"] = 0.0;
    c["cmd_rate_limit_dps"] = 0.0;
    c["strategy_transfer_time_s"] = 0.0;
    c["ballistic_trajectory"]["gravity"] = 9.8;
    c["ballistic_trajectory"]["resistance"] = 0.0;
    return c;
}

ArmorTarget make_target(
    const TimePoint& timestamp,
    ArmorClass armor_class,
    const Vec3& center,
    double car_yaw,
    double vyaw,
    double h = 0.0,
    double r1 = 0.25,
    double r2 = 0.25
) {
    ArmorTarget target;
    target.target_number = armor_class;
    target.track_state.tracker_state = ArmorTarget::TrackState::TRACKING;
    target.cfg.lost_time_thres = 1.0;
    target.last_update = timestamp;
    target.set_target_state([&](armor_point_motion_model::State& state) {
        namespace idx = armor_point_motion_model::idx;
        state.x.setZero();
        state.x[idx::CX] = center.x();
        state.x[idx::CY] = center.y();
        state.x[idx::CZ] = center.z();
        state.x[idx::C_ROT_Z] = car_yaw;
        state.x[idx::VYAW] = vyaw;
        state.x[idx::LOG_R1] = std::log(r1);
        state.x[idx::LOG_R2] = std::log(r2);
        state.x[idx::H] = h;
        state.timestamp = timestamp;
        state.frame_id = 1;
    });
    return target;
}

ISO3 pose_with_yaw(double yaw, const Vec3& translation = Vec3::Zero()) {
    ISO3 pose = ISO3::Identity();
    pose.translation() = translation;
    pose.linear() = Eigen::AngleAxisd(yaw, Vec3::UnitZ()).toRotationMatrix();
    return pose;
}

void test_config_parsing_and_yaml() {
    {
        HeavyAimer aimer { YAML::Node() };
        require(!aimer.enabled(), "heavy_aimer.enable must default to false");
        require(
            aimer.strategy() == HeavyAimStrategy::SingleOrCenter,
            "strategy must default to single_or_center"
        );
        require(
            aimer.center_z_mode() == CenterAxisZMode::Auto,
            "center_z_mode must default to auto"
        );
    }

    auto expect_invalid = [](YAML::Node config, const std::string& message) {
        bool threw = false;
        try {
            HeavyAimer unused(config);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, message);
    };

    {
        auto c = make_config();
        c["strategy"] = "bogus";
        expect_invalid(c, "invalid strategy must throw");
    }
    {
        auto c = make_config();
        c["center_z_mode"] = "bogus";
        expect_invalid(c, "invalid center_z_mode must throw");
    }
    {
        auto c = make_config();
        c["shooting_range_h"] = 0.0;
        expect_invalid(c, "non-positive shooting_range_h must throw");
    }
    {
        auto c = make_config();
        c["fire_gate_yaw_enter_deg"] = 2.0;
        c["fire_gate_yaw_exit_deg"] = 1.0;
        expect_invalid(c, "fire gate exit < enter must throw");
    }
    {
        auto c = make_config();
        c["center_fire_delay"] = 0.0;
        c["fire_delay_spread"] = 0.1;
        expect_invalid(c, "fire_delay_spread beyond base delay must throw");
    }
    {
        auto c = make_config();
        c["max_armor_angle_deg"] = 90.0;
        expect_invalid(c, "max_armor_angle_deg >= 90 must throw");
    }

    const auto dong = YAML::LoadFile("config/dong.yaml");
    HeavyAimer dong_aimer(dong["heavy_aimer"]);
    require(dong_aimer.enabled(), "dong.yaml must enable heavy_aimer");
    require(dong_aimer.strategy() == HeavyAimStrategy::CenterOnly, "dong.yaml strategy");
    require(dong_aimer.center_z_mode() == CenterAxisZMode::Auto, "dong.yaml center_z_mode");

    const auto sentry = YAML::LoadFile("config/sentry.yaml");
    HeavyAimer sentry_aimer(sentry["heavy_aimer"]);
    require(!sentry_aimer.enabled(), "sentry.yaml heavy_aimer must be disabled by default");
}

void test_center_geometry_with_translated_shoot() {
    auto config = make_config(true);
    config["center_z_mode"] = "mean";
    HeavyAimer aimer(config);

    const auto now = Clock::now();
    const Vec3 center(4.0, 1.0, 0.1);
    auto target = make_target(now, ArmorClass::NO3, center, 0.2, 0.0, 0.2, 0.2, 0.3);
    const Vec3 shoot_translation(0.1, 0.05, 0.02);
    const ISO3 shoot = pose_with_yaw(0.0, shoot_translation);
    const ISO3 gimbal = pose_with_yaw(0.0);

    const auto cmd = aimer.aim(target, 1000.0, shoot, gimbal);
    require(cmd.appear && cmd.is_valid(), "center geometry command must be valid");
    require(aimer.is_center_mode_active(), "center_only must activate center mode");

    const Vec3 center_from_shoot = center - shoot_translation;
    const double distance = std::hypot(center_from_shoot.x(), center_from_shoot.y());
    const double center_yaw = std::atan2(center_from_shoot.y(), center_from_shoot.x());
    const double r_ref = 0.5 * (0.2 + 0.3);
    const double z_ref = center.z() + 0.5 * 0.2;
    const double d_front = distance - r_ref;
    const Vec3 expected_point(
        shoot_translation.x() + d_front * std::cos(center_yaw),
        shoot_translation.y() + d_front * std::sin(center_yaw),
        z_ref
    );
    const Vec3 expected_from_shoot = expected_point - shoot_translation;
    const auto ballistic = BallisticTrajectory(config["ballistic_trajectory"])
                               .solve_pitch_and_flytime(expected_from_shoot, 1000.0);
    require(ballistic.has_value(), "expected ballistic solution must exist");

    const double expected_yaw_deg =
        angles::to_degrees(std::atan2(expected_from_shoot.y(), expected_from_shoot.x()));
    const double expected_pitch_deg = angles::to_degrees(ballistic->first);
    require(
        std::abs(cmd.target_yaw - expected_yaw_deg) < 1e-7,
        "center yaw must use shoot + (d-r_ref)*dir without double subtraction"
    );
    require(
        std::abs(cmd.target_pitch - expected_pitch_deg) < 1e-7,
        "center pitch must target plate-independent z_ref"
    );
    require(
        (cmd.aim_point.pose.translation() - expected_point).norm() < 1e-9,
        "center mode cmd.aim_point.pose must sit on the front center-axis point"
    );

    auto sentry_target = make_target(now, ArmorClass::SENTRY, center, 0.2, 0.0, 0.2, 0.2, 0.3);
    const auto sentry_cmd = aimer.aim(sentry_target, 1000.0, shoot, gimbal);
    require(
        sentry_cmd.appear && sentry_cmd.is_valid()
            && std::abs(sentry_cmd.target_yaw - expected_yaw_deg) < 1e-7
            && std::abs(sentry_cmd.target_pitch - expected_pitch_deg) < 1e-7,
        "ArmorClass::SENTRY must use 4-plate center_z_mode"
    );
}

void test_spinning_center_has_no_plate_switch_jumps() {
    for (double vyaw: { 6.0, 10.0 }) {
        for (double h: { 0.0, 0.10 }) {
            auto config = make_config(true);
            HeavyAimer aimer(config);
            const ISO3 shoot = pose_with_yaw(0.0);
            const ISO3 gimbal = pose_with_yaw(0.0);

            double first_yaw = 0.0;
            double first_pitch = 0.0;
            for (int step = 0; step < 72; ++step) {
                const double car_yaw = step * 2.0 * M_PI / 72.0;
                const auto target = make_target(
                    Clock::now(),
                    ArmorClass::NO3,
                    Vec3(4.0, 0.0, 0.0),
                    car_yaw,
                    vyaw,
                    h,
                    0.25,
                    0.25
                );
                const auto cmd = aimer.aim(target, 1000.0, shoot, gimbal);
                require(cmd.appear && cmd.is_valid(), "spinning command must be valid");
                if (step == 0) {
                    first_yaw = cmd.yaw;
                    first_pitch = cmd.pitch;
                } else {
                    require(
                        std::abs(cmd.yaw - first_yaw) < 1e-7,
                        "center yaw must not jump when armor plates switch"
                    );
                    require(
                        std::abs(cmd.pitch - first_pitch) < 1e-7,
                        "center pitch must not jump when armor plates switch"
                    );
                }
            }
        }
    }
}

double center_fly_time_for_test() {
    YAML::Node ballistic_cfg;
    ballistic_cfg["gravity"] = 9.8;
    ballistic_cfg["resistance"] = 0.0;
    BallisticTrajectory ballistic(ballistic_cfg);
    const auto solution = ballistic.solve_pitch_and_flytime(Vec3(3.75, 0.0, 0.0), 1000.0);
    require(solution.has_value(), "center fly time setup must solve");
    return solution->second;
}

ArmorTarget make_crossing_target(double center_fire_delay, double impact_car_yaw) {
    constexpr double vyaw = 15.0;
    const double fly_time = center_fly_time_for_test();
    const double now_yaw = impact_car_yaw - vyaw * (center_fire_delay + fly_time);
    return make_target(
        Clock::now(),
        ArmorClass::NO3,
        Vec3(4.0, 0.0, 0.0),
        now_yaw,
        vyaw,
        0.0,
        0.25,
        0.25
    );
}

void test_fire_window_precision_delay_and_gate() {
    const ISO3 centered_shoot = pose_with_yaw(0.0);
    const ISO3 centered_gimbal = pose_with_yaw(0.0);

    {
        auto config = make_config(true);
        HeavyAimer aimer(config);
        const auto target = make_crossing_target(0.0, 45.0 * M_PI / 180.0);
        const auto cmd = aimer.aim(target, 1000.0, centered_shoot, centered_gimbal);
        require(
            cmd.appear && !cmd.fire_advice,
            "45-degree plate gap must not fire with max_armor_angle_deg=35"
        );
    }

    {
        auto config = make_config(true);
        HeavyAimer aimer(config);
        const auto target = make_crossing_target(0.0, 0.0);
        const auto cmd = aimer.aim(target, 1000.0, centered_shoot, centered_gimbal);
        require(
            cmd.appear && cmd.fire_advice,
            "center crossing must fire inside the narrow armor window"
        );
    }

    {
        auto config = make_config(true);
        config["center_fire_delay"] = 0.03;
        HeavyAimer aimer(config);
        const auto target = make_crossing_target(0.03, 0.0);
        const auto cmd = aimer.aim(target, 1000.0, centered_shoot, centered_gimbal);
        require(
            cmd.appear && cmd.fire_advice,
            "center_fire_delay must phase-shift the predicted armor crossing"
        );
    }

    {
        auto config = make_config(true);
        HeavyAimer aimer(config);
        const double fly_time = center_fly_time_for_test();
        const double now_yaw = -15.0 * (0.03 + fly_time);
        const auto target =
            make_target(Clock::now(), ArmorClass::NO3, Vec3(4.0, 0.0, 0.0), now_yaw, 15.0);
        const auto cmd = aimer.aim(target, 1000.0, centered_shoot, centered_gimbal);
        require(
            cmd.appear && !cmd.fire_advice,
            "center_fire_delay=0 must not fire for a crossing phased for 30 ms"
        );
    }

    {
        auto config = make_config(true);
        config["min_enable_yaw_deg"] = 30.0;
        config["max_armor_angle_deg"] = 10.0;
        HeavyAimer aimer(config);
        const auto target =
            make_target(Clock::now(), ArmorClass::NO3, Vec3(4.0, 1.0, 0.0), 0.0, 0.0);
        const auto cmd = aimer.aim(target, 1000.0, centered_shoot, centered_gimbal);
        require(
            cmd.appear && !cmd.fire_advice,
            "max_armor_angle_deg must reject an obliquely facing armor"
        );
    }
    {
        auto config = make_config(true);
        config["min_enable_yaw_deg"] = 30.0;
        config["max_armor_angle_deg"] = 35.0;
        HeavyAimer aimer(config);
        const auto target =
            make_target(Clock::now(), ArmorClass::NO3, Vec3(4.0, 1.0, 0.0), 0.0, 0.0);
        const auto cmd = aimer.aim(target, 1000.0, centered_shoot, centered_gimbal);
        require(
            cmd.appear && cmd.fire_advice,
            "max_armor_angle_deg=35 must allow the front-facing armor"
        );
    }

    {
        auto config = make_config(true);
        config["center_fire_delay"] = 0.03;
        config["fire_gate_enable"] = true;
        config["fire_gate_yaw_enter_deg"] = 1.0;
        config["fire_gate_yaw_exit_deg"] = 1.5;
        config["fire_gate_hold_ms"] = 0.0;
        HeavyAimer aimer(config);
        const auto target = make_crossing_target(0.03, 0.0);
        const ISO3 off_shoot = pose_with_yaw(angles::from_degrees(10.0));
        const ISO3 off_gimbal = pose_with_yaw(angles::from_degrees(10.0));
        const auto blocked = aimer.aim(target, 1000.0, off_shoot, off_gimbal);
        require(
            blocked.appear && !blocked.fire_advice,
            "fire_gate must block when actual gimbal yaw is off center"
        );

        aimer.reset();
        const auto settled_target = make_crossing_target(0.03, 0.0);
        const auto fired = aimer.aim(settled_target, 1000.0, centered_shoot, centered_gimbal);
        require(
            fired.appear && fired.fire_advice,
            "fire_gate must fire with zero lag once gimbal is settled on center"
        );
    }

    {
        auto config = make_config(true);
        config["center_fire_delay"] = 0.03;
        config["fire_delay_spread"] = 0.02;
        HeavyAimer aimer(config);
        const auto target = make_crossing_target(0.03, 0.0);
        const auto cmd = aimer.aim(target, 1000.0, centered_shoot, centered_gimbal);
        require(
            cmd.appear && !cmd.fire_advice,
            "fire_delay_spread must require hit condition across all delay samples"
        );
    }
}

void test_strategy_selection() {
    {
        auto single_config = make_config(false);
        HeavyAimer single_aimer(single_config);
        const auto target = make_target(
            Clock::now(),
            ArmorClass::NO3,
            Vec3(4.0, 1.0, 0.0),
            angles::from_degrees(30.0),
            0.0
        );
        const auto cmd = single_aimer.aim(target, 1000.0, pose_with_yaw(0.0), pose_with_yaw(0.0));
        require(cmd.appear, "stationary single strategy command must be valid");
        require(
            !single_aimer.is_center_mode_active(),
            "stationary target must remain in single-armor mode"
        );

        auto center_config = make_config(true);
        HeavyAimer center_aimer(center_config);
        const auto center_target = make_target(
            Clock::now(),
            ArmorClass::NO3,
            Vec3(4.0, 1.0, 0.0),
            angles::from_degrees(30.0),
            0.0
        );
        const auto center_cmd =
            center_aimer.aim(center_target, 1000.0, pose_with_yaw(0.0), pose_with_yaw(0.0));
        require(center_aimer.is_center_mode_active(), "center_only must always use center mode");
        require(
            std::abs(center_cmd.target_yaw - cmd.target_yaw) > 0.1,
            "stationary single-armor aim must differ from car-center aim"
        );
    }

    {
        auto config = make_config(false);
        HeavyAimer aimer(config);
        const auto target =
            make_target(Clock::now(), ArmorClass::NO3, Vec3(4.0, 0.0, 0.0), 0.2, 6.0);
        const auto cmd = aimer.aim(target, 1000.0, pose_with_yaw(0.0), pose_with_yaw(0.0));
        require(
            cmd.appear && aimer.is_center_mode_active(),
            "spinning target must transfer to center mode"
        );
    }
}

void test_command_conditioning_and_reset() {
    const ISO3 shoot = pose_with_yaw(0.0);
    const ISO3 gimbal = pose_with_yaw(0.0);

    {
        auto config = make_config(true);
        config["cmd_lpf_tau_s"] = 0.5;
        HeavyAimer aimer(config);
        const auto first = aimer.aim(
            make_target(Clock::now(), ArmorClass::NO3, Vec3(4.0, 0.0, 0.0), 0.0, 0.0),
            1000.0,
            shoot,
            gimbal
        );
        const auto second = aimer.aim(
            make_target(Clock::now(), ArmorClass::NO3, Vec3(4.0, 1.0, 0.0), 0.0, 0.0),
            1000.0,
            shoot,
            gimbal
        );
        require(first.appear && second.appear, "LPF commands must be valid");
        require(
            std::abs(second.yaw - first.yaw) < 0.1,
            "cmd_lpf_tau_s must smooth a sudden center-axis yaw step"
        );
        require(
            std::abs(second.target_yaw - second.yaw) > 1.0,
            "LPF output must lag the unsmoothed target command"
        );
    }

    {
        auto config = make_config(true);
        config["cmd_rate_limit_dps"] = 10.0;
        HeavyAimer aimer(config);
        const auto first = aimer.aim(
            make_target(Clock::now(), ArmorClass::NO3, Vec3(4.0, 0.0, 0.0), 0.0, 0.0),
            1000.0,
            shoot,
            gimbal
        );
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const auto second = aimer.aim(
            make_target(Clock::now(), ArmorClass::NO3, Vec3(4.0, 1.0, 0.0), 0.0, 0.0),
            1000.0,
            shoot,
            gimbal
        );
        require(first.appear && second.appear, "rate-limited commands must be valid");
        require(
            std::abs(second.yaw - first.yaw) < 0.5,
            "cmd_rate_limit_dps must limit command step over elapsed time"
        );
        require(std::abs(second.v_yaw) <= 10.01, "cmd.v_yaw must be clamped to cmd_rate_limit_dps");

        aimer.reset();
        const auto after_reset = aimer.aim(
            make_target(Clock::now(), ArmorClass::NO3, Vec3(4.0, 1.0, 0.0), 0.0, 0.0),
            1000.0,
            shoot,
            gimbal
        );
        require(after_reset.appear, "post-reset command must be valid");
        require(
            std::abs(after_reset.yaw - after_reset.target_yaw) < 1e-7,
            "reset() must clear LPF and rate-limit state"
        );
    }
}

void test_center_aim_point_and_explicit_timestamp() {
    auto config = make_config(true);
    config["cmd_lpf_tau_s"] = 0.02;
    config["cmd_rate_limit_dps"] = 90.0;
    HeavyAimer aimer(config);

    const ISO3 shoot = pose_with_yaw(0.0);
    const ISO3 gimbal = pose_with_yaw(0.0);
    const TimePoint t0 = Clock::now();
    const Vec3 center(2.0, 0.0, -0.22);
    const double r = 0.22;
    const Vec3 expected_front(center.x() - r, center.y(), center.z());

    for (int step = 0; step < 50; ++step) {
        const TimePoint now = t0 + std::chrono::milliseconds(step * 52);
        const double car_yaw = -0.5 + 3.1 * (step * 0.052);
        const auto target =
            make_target(now, ArmorClass::NO2, center, car_yaw, 3.1, 0.0, r, r);
        const auto cmd = aimer.aim(target, 11.5, shoot, gimbal, now);
        require(cmd.appear && cmd.is_valid(), "explicit-timestamp command must be valid");
        require(aimer.is_center_mode_active(), "center_only must activate center mode");
        require(
            (cmd.aim_point.pose.translation() - expected_front).norm() < 1e-7,
            "center_mode aim_point must remain fixed on front center axis across plate rotation"
        );
        if (step > 0) {
            require(
                std::abs(cmd.v_yaw) < 1e-4 && std::abs(cmd.v_pitch) < 1e-4,
                "stationary spinning target with explicit timestamps must yield near-zero v_yaw/v_pitch"
            );
        }
    }
}

} // namespace

int main() {
    test_config_parsing_and_yaml();
    test_center_geometry_with_translated_shoot();
    test_spinning_center_has_no_plate_switch_jumps();
    test_fire_window_precision_delay_and_gate();
    test_strategy_selection();
    test_command_conditioning_and_reset();
    test_center_aim_point_and_explicit_timestamp();
    std::cout << "PASS: heavy_aimer_test\n";
    return 0;
}

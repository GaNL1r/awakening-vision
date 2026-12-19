#pragma once
#include "utils/drivers/telemetry_protocol.hpp"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

namespace awakening::utils::tf {

// 非同轴双 Yaw 云台运动学偏心补偿（大 Pitch 由限位块固定，IMU 安装在发射头上）。
//
// 坐标系（FLU：+X 前、+Y 左、+Z 上）：
// - GIMBAL_ODOM 原点位于大 Yaw 旋转轴心（只随底盘平动，不随大 Yaw 转动位移）。
// - BIG_YAW     位于大 Yaw 旋转轴心，绕 +Z 旋转 yaw_big = yaw_imu - small_yaw。
// - SMALL_YAW   相对 BIG_YAW 固定平移 small_yaw_in_big_yaw，再绕 +Z 旋转 small_yaw（总偏航角 = yaw_imu）。
// - GIMBAL      发射头（小 Pitch 轴心），相对 SMALL_YAW 固定平移 gimbal_in_small_yaw，
//               世界系姿态直接取高精度头部 IMU 旋转 R_ZYX(roll, pitch, yaw_imu)。
//
// 因此发射头在 GIMBAL_ODOM 中的实时 3D 平移为：
//   t = R_z(yaw_imu - small_yaw) * small_yaw_in_big_yaw
//     + R_z(yaw_imu)             * gimbal_in_small_yaw
// 当 enable == false 时退化为零平移（完全兼容单 Yaw 云台）。
struct DualYawKinematics {
    bool enable = false;
    Eigen::Vector3d small_yaw_in_big_yaw = Eigen::Vector3d::Zero();
    Eigen::Vector3d gimbal_in_small_yaw = Eigen::Vector3d::Zero();
    double small_yaw_sign = 1.0;
    double small_yaw_offset_deg = 0.0;

    static double deg2rad(double deg) noexcept {
        return deg * (std::numbers::pi / 180.0);
    }

    static Eigen::Vector3d load_vec3(const YAML::Node& node, const std::string& key) {
        if (!node || !node[key]) {
            return Eigen::Vector3d::Zero();
        }
        const auto v = node[key];
        if (!v.IsSequence() || v.size() != 3) {
            throw std::invalid_argument("tf.dual_yaw." + key + " must be a 3-element sequence [x, y, z]");
        }
        Eigen::Vector3d out(v[0].as<double>(), v[1].as<double>(), v[2].as<double>());
        if (!out.allFinite()) {
            throw std::invalid_argument("tf.dual_yaw." + key + " contains non-finite values");
        }
        return out;
    }

    static DualYawKinematics load(const YAML::Node& tf_node) {
        DualYawKinematics cfg;
        if (!tf_node || !tf_node["dual_yaw"]) {
            return cfg;
        }
        const auto dy = tf_node["dual_yaw"];
        cfg.enable = dy["enable"] ? dy["enable"].as<bool>(false) : false;
        cfg.small_yaw_in_big_yaw = load_vec3(dy, "small_yaw_in_big_yaw");
        cfg.gimbal_in_small_yaw = load_vec3(dy, "gimbal_in_small_yaw");
        cfg.small_yaw_sign = dy["small_yaw_sign"] ? dy["small_yaw_sign"].as<double>(1.0) : 1.0;
        cfg.small_yaw_offset_deg =
            dy["small_yaw_offset_deg"] ? dy["small_yaw_offset_deg"].as<double>(0.0) : 0.0;
        if (!std::isfinite(cfg.small_yaw_sign) || std::abs(cfg.small_yaw_sign) < 1e-9
            || !std::isfinite(cfg.small_yaw_offset_deg)) {
            throw std::invalid_argument("invalid tf.dual_yaw sign or offset");
        }
        return cfg;
    }

    double small_yaw_rad(const TongjiTelemetry& state) const noexcept {
        if (!state.has_small_yaw) {
            return 0.0;
        }
        return deg2rad(small_yaw_sign * (static_cast<double>(state.small_yaw) - small_yaw_offset_deg));
    }

    double big_yaw_rad(const TongjiTelemetry& state) const noexcept {
        return deg2rad(static_cast<double>(state.yaw)) - small_yaw_rad(state);
    }

    Eigen::Vector3d compute_gimbal_translation(const TongjiTelemetry& state) const noexcept {
        if (!enable) {
            return Eigen::Vector3d::Zero();
        }
        const double yaw_imu = deg2rad(static_cast<double>(state.yaw));
        const double yaw_big = yaw_imu - small_yaw_rad(state);
        return Eigen::AngleAxisd(yaw_big, Eigen::Vector3d::UnitZ()) * small_yaw_in_big_yaw
            + Eigen::AngleAxisd(yaw_imu, Eigen::Vector3d::UnitZ()) * gimbal_in_small_yaw;
    }

    Eigen::Isometry3d compute_big_yaw_in_gimbal_odom(const TongjiTelemetry& state) const noexcept {
        Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
        T.linear() = Eigen::AngleAxisd(big_yaw_rad(state), Eigen::Vector3d::UnitZ()).toRotationMatrix();
        return T;
    }
};

} // namespace awakening::utils::tf

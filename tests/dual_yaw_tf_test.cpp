#include "utils/dual_yaw_tf.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <numbers>

using awakening::TongjiTelemetry;
using awakening::utils::tf::DualYawKinematics;

namespace {
bool near(double a, double b, double tol = 1e-6) {
    return std::abs(a - b) <= tol;
}
bool vec_near(const Eigen::Vector3d& a, const Eigen::Vector3d& b, double tol = 1e-6) {
    return (a - b).norm() <= tol;
}
} // namespace

int main() {
    // 1. 缺省配置与 enable=false：必须严格零平移，向后兼容旧车。
    {
        const auto empty_cfg = DualYawKinematics::load(YAML::Load("{}"));
        assert(!empty_cfg.enable);
        TongjiTelemetry s{};
        s.yaw = 35.0f;
        s.small_yaw = -20.0f;
        s.has_small_yaw = true;
        assert(vec_near(empty_cfg.compute_gimbal_translation(s), Eigen::Vector3d::Zero()));
    }

    // 2. 三号图纸实测参数（大 Pitch 限位锁死在高位）。
    const auto tf_yaml = YAML::Load(R"(
dual_yaw:
  enable: true
  small_yaw_in_big_yaw: [0.1150, 0.0, 0.0440]
  gimbal_in_small_yaw: [-0.1057, 0.0, 0.1340]
  small_yaw_sign: 1.0
  small_yaw_offset_deg: 0.0
)");
    const auto kin = DualYawKinematics::load(tf_yaml);
    assert(kin.enable);

    // 2a. yaw_imu=0, small_yaw=0：前伸 115mm 与后缩 105.7mm 几乎抵消，仅偏前 9.3mm。
    {
        TongjiTelemetry s{};
        s.yaw = 0.0f;
        s.small_yaw = 0.0f;
        s.has_small_yaw = true;
        const auto t = kin.compute_gimbal_translation(s);
        assert(vec_near(t, Eigen::Vector3d(0.0093, 0.0, 0.1780)));
    }

    // 2b. 大 Yaw 不动（yaw_big=0），小 Yaw 逆时针转 90°（yaw_imu=90, small_yaw=90）：
    //     小 Yaw 轴仍在 (+0.1150, 0, 0.0440)，头部相对小 Yaw 沿 +90° 方向后缩 -> (0, -0.1057, 0.1340)。
    {
        TongjiTelemetry s{};
        s.yaw = 90.0f;
        s.small_yaw = 90.0f;
        s.has_small_yaw = true;
        const auto t = kin.compute_gimbal_translation(s);
        assert(vec_near(t, Eigen::Vector3d(0.1150, -0.1057, 0.1780)));
        const double r_xy = std::hypot(t.x(), t.y());
        assert(near(r_xy, std::hypot(0.1150, 0.1057), 1e-6));
        // big_yaw 应保持 0°
        const auto T_big = kin.compute_big_yaw_in_gimbal_odom(s);
        assert((T_big.linear() - Eigen::Matrix3d::Identity()).norm() < 1e-9);
    }

    // 2c. 头部锁死目标（yaw_imu=15° 不变），大 Yaw 从 0° 转到 120°：
    //     验证 big_yaw = yaw_imu - small_yaw，且大 Yaw 旋转带来的发射头圆弧轨迹精确闭合。
    for (double big_deg : {0.0, 30.0, 60.0, 90.0, 120.0, -75.0}) {
        const double imu_deg = 15.0;
        const double small_deg = imu_deg - big_deg;
        TongjiTelemetry s{};
        s.yaw = static_cast<float>(imu_deg);
        s.small_yaw = static_cast<float>(small_deg);
        s.has_small_yaw = true;

        const double big_rad = DualYawKinematics::deg2rad(big_deg);
        const double imu_rad = DualYawKinematics::deg2rad(imu_deg);
        const Eigen::Vector3d expected(
            0.1150 * std::cos(big_rad) - 0.1057 * std::cos(imu_rad),
            0.1150 * std::sin(big_rad) - 0.1057 * std::sin(imu_rad),
            0.1780
        );
        assert(vec_near(kin.compute_gimbal_translation(s), expected, 1e-5));
        const auto T_big = kin.compute_big_yaw_in_gimbal_odom(s);
        const Eigen::Matrix3d R_big_exp =
            Eigen::AngleAxisd(big_rad, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        assert((T_big.linear() - R_big_exp).norm() < 1e-5);
    }

    // 3. 编码器反向（small_yaw_sign = -1）与零位偏置（small_yaw_offset_deg = 10）。
    {
        const auto rev_yaml = YAML::Load(R"(
dual_yaw:
  enable: true
  small_yaw_in_big_yaw: [0.1150, 0.0, 0.0440]
  gimbal_in_small_yaw: [-0.1057, 0.0, 0.1340]
  small_yaw_sign: -1.0
  small_yaw_offset_deg: 10.0
)");
        const auto rkin = DualYawKinematics::load(rev_yaml);
        TongjiTelemetry s{};
        s.yaw = 90.0f;
        s.small_yaw = -80.0f; // (-80 - 10) * (-1) = +90 deg -> yaw_big = 0 deg
        s.has_small_yaw = true;
        assert(vec_near(rkin.compute_gimbal_translation(s), Eigen::Vector3d(0.1150, -0.1057, 0.1780), 1e-5));
    }

    // 4. 非法配置抛异常。
    {
        bool threw = false;
        try {
            DualYawKinematics::load(YAML::Load("dual_yaw:\n  enable: true\n  small_yaw_in_big_yaw: [0.1, 0.2]\n"));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }

    // 5. 校验项目真实配置文件 config/dong.yaml 与 config/sentry.yaml 可被 yaml-cpp 正常解析。
    for (const char* path : {"config/dong.yaml", "config/sentry.yaml"}) {
        const auto root = YAML::LoadFile(path);
        assert(root["serial"]["telemetry_small_yaw_id"].as<int>() == -1);
        const auto dy = DualYawKinematics::load(root["tf"]);
        assert(!dy.enable);
        assert(vec_near(dy.small_yaw_in_big_yaw, Eigen::Vector3d(0.1150, 0.0, 0.0440)));
        assert(vec_near(dy.gimbal_in_small_yaw, Eigen::Vector3d(-0.1057, 0.0, 0.1340)));
    }

    std::cout << "PASS: DualYawKinematics (zero fallback, 9.3mm/156.2mm offsets, big_yaw sweep, sign/offset, invalid YAML, real configs)\n";
    return 0;
}

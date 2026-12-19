#pragma once
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
namespace awakening {
struct TongjiTelemetry {
    static constexpr size_t kBasePayloadSize = 28;
    static constexpr size_t kSmallYawBlockSize = 6;
    static constexpr size_t kDualYawPayloadSize = kBasePayloadSize + kSmallYawBlockSize;

    float yaw, pitch, roll, bullet_speed;
    // Firmware calls the last wire field color, but assigns uint8 robot_id to it.
    int32_t mode, robot_id;
    // 可选：双 Yaw 云台小 Yaw 相对大 Yaw 编码器角（deg，未配置 small_yaw_id 时 has_small_yaw=false）。
    float small_yaw = 0.0f;
    bool has_small_yaw = false;

    static constexpr size_t expected_payload_size(int small_yaw_id) noexcept {
        return small_yaw_id > 0 ? kDualYawPayloadSize : kBasePayloadSize;
    }
    static uint16_t u16(const uint8_t* p) {
        return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    }
    static uint32_t u32(const uint8_t* p) {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8)
            | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    }
    static float f32(const uint8_t* p) {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        const auto bits = u32(p);
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    static bool decode(const uint8_t* p, size_t size, int gimbal_id, int shoot_id,
                       TongjiTelemetry& out, int small_yaw_id = -1) {
        // GimbalSend: 3 float + 2 int32 (20B); ShootSend: 1 float (4B);
        // Optional SmallYawSend: 1 float (4B); each preceded by int16 ID (2B).
        if (p == nullptr || gimbal_id <= 0 || shoot_id <= 0
            || gimbal_id > 32767 || shoot_id > 32767 || gimbal_id == shoot_id)
            return false;
        const bool expect_small_yaw = small_yaw_id != -1;
        if (expect_small_yaw
            && (small_yaw_id <= 0 || small_yaw_id > 32767
                || small_yaw_id == gimbal_id || small_yaw_id == shoot_id))
            return false;
        if (size != expected_payload_size(small_yaw_id))
            return false;
        TongjiTelemetry value{};
        bool have_gimbal = false, have_shoot = false, have_small_yaw = false;
        size_t offset = 0;
        while (offset < size) {
            if (size - offset < 2) return false;
            const auto id = u16(p + offset);
            offset += 2;
            if (id == gimbal_id && !have_gimbal && size - offset >= 20) {
                value.yaw = f32(p + offset);
                value.pitch = f32(p + offset + 4);
                value.roll = f32(p + offset + 8);
                const auto mode = u32(p + offset + 12);
                const auto robot_id = u32(p + offset + 16);
                if (mode > 255 || robot_id > 255) return false;
                value.mode = static_cast<int32_t>(mode);
                value.robot_id = static_cast<int32_t>(robot_id);
                have_gimbal = true;
                offset += 20;
            } else if (id == shoot_id && !have_shoot && size - offset >= 4) {
                value.bullet_speed = f32(p + offset);
                have_shoot = true;
                offset += 4;
            } else if (expect_small_yaw && id == small_yaw_id && !have_small_yaw
                       && size - offset >= 4) {
                value.small_yaw = f32(p + offset);
                value.has_small_yaw = true;
                have_small_yaw = true;
                offset += 4;
            } else {
                return false;
            }
        }
        if (!have_gimbal || !have_shoot || (expect_small_yaw && !have_small_yaw)
            || !std::isfinite(value.yaw) || !std::isfinite(value.pitch)
            || !std::isfinite(value.roll) || !std::isfinite(value.bullet_speed)
            || !std::isfinite(value.small_yaw) || value.bullet_speed < 0)
            return false;
        out = value;
        return true;
    }
};

// No sync marker and no CRC exist in the source protocol. Never scan arbitrary
// bytes for a plausible length: a framing fault requires a new connection.
class TelemetryStream {
public:
    using Clock = std::chrono::steady_clock;
    explicit TelemetryStream(
        std::chrono::milliseconds timeout = std::chrono::milliseconds(1000),
        std::size_t expected_payload_size = TongjiTelemetry::kBasePayloadSize
    )
        : timeout_(timeout), expected_payload_size_(expected_payload_size) {
        if (timeout.count() <= 0) throw std::invalid_argument("frame timeout must be positive");
        if (expected_payload_size_ != TongjiTelemetry::kBasePayloadSize
            && expected_payload_size_ != TongjiTelemetry::kDualYawPayloadSize)
            throw std::invalid_argument("unsupported telemetry payload size");
    }
    void reset() { used_ = 0; started_.reset(); failed_ = false; }
    bool expired(Clock::time_point now) const {
        return started_ && now - *started_ >= timeout_;
    }
    bool failed() const { return failed_; }
    std::size_t buffered() const { return used_; }
    std::size_t expected_payload_size() const noexcept { return expected_payload_size_; }
    template<class Callback>
    bool feed(const uint8_t* data, std::size_t size, Clock::time_point now, Callback on_frame) {
        if (failed_ || expired(now) || (data == nullptr && size != 0)) {
            failed_ = true;
            return false;
        }
        const std::size_t frame_size = 2 + expected_payload_size_;
        for (std::size_t i = 0; i < size; ++i) {
            if (used_ == 0) started_ = now;
            bytes_[used_++] = data[i];
            if (used_ == 2 && TongjiTelemetry::u16(bytes_.data()) != expected_payload_size_) {
                failed_ = true;
                return false;
            }
            if (used_ == frame_size) {
                on_frame(bytes_.data() + 2, expected_payload_size_);
                used_ = 0;
                started_.reset();
            }
        }
        return true;
    }
private:
    std::array<uint8_t, 2 + TongjiTelemetry::kDualYawPayloadSize> bytes_{};
    std::size_t used_ = 0;
    std::optional<Clock::time_point> started_;
    std::chrono::milliseconds timeout_;
    std::size_t expected_payload_size_ = TongjiTelemetry::kBasePayloadSize;
    bool failed_ = false;
};
} // namespace awakening

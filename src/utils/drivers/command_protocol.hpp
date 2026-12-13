#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace awakening {
// control-2026 (stm32-f4 / sentry_omni_gimbal) 上位机->下位机线格式：
//   int16 total_len(=各记录 2+载荷 之和) | (int16 id, payload)*
//   id 1 -> {float yaw; float pitch;}
//   id 2 -> {int32 fire_flag;}
//   id 3 -> {float v_yaw; float v_pitch;}    // deg/s   （仅 38 B 协议）
//   id 4 -> {float a_yaw; float a_pitch;}    // deg/s^2 （仅 38 B 协议）
// 全小端，无 CRC，无握手。必须「一次 write 恰好一帧 18 或 38 字节」。
// 这只是发送接口约束，不能保证 USB 回调边界；固件仍需按实际接收长度处理拆包/粘包。
//
// 两套协议并存，由 config 的 serial.protocol 选择（默认 18，行为与改动前完全一致）：
//   18：老固件，只有 id1/id2。跑到新车上不用重编。
//   38：新固件，追加 id3/id4 的 v/a 前馈。只认识 id1/id2 的固件会忽略尾段，
//       但如果它按固定 18 字节切帧就会错位——所以必须显式配成 38 才发。
class VisionCommand {
public:
    enum class Protocol : std::size_t {
        Legacy18 = 18,
        Feedforward38 = 38,
    };

    static constexpr int16_t kGimbalId = 1;
    static constexpr int16_t kShootId = 2;
    static constexpr int16_t kVelocityId = 3;
    static constexpr int16_t kAccelerationId = 4;
    static constexpr std::size_t kFrameSize = 18;
    static constexpr std::size_t kFrameSizeVa = 38;
    static constexpr int16_t kPayloadSize = 16;
    static constexpr int16_t kPayloadSizeVa = 36;
    static constexpr float kZeroHoldNudgeDeg = 0.0001f;

    static constexpr std::size_t frame_size(Protocol p) noexcept {
        return p == Protocol::Feedforward38 ? kFrameSizeVa : kFrameSize;
    }

    // 老接口：18 字节，id1{角} + id2{开火}。sentry 等仍按这个调用，行为不变。
    static std::vector<uint8_t> encode(float yaw_deg, float pitch_deg, bool fire) {
        std::vector<uint8_t> out;
        out.reserve(kFrameSize);
        put16(out, kPayloadSize);             // (2+8) + (2+4)
        put16(out, kGimbalId);
        put_f32(out, yaw_deg);
        put_f32(out, pitch_deg);
        put16(out, kShootId);
        put_i32(out, fire ? 1 : 0);
        return out;
    }

    // 带 v/a 的接口；protocol 决定实际线长。18 模式下 v/a 参数被忽略。
    static std::vector<uint8_t> encode(
        float yaw_deg,
        float pitch_deg,
        bool fire,
        float v_yaw_deg_s,
        float v_pitch_deg_s,
        float a_yaw_deg_s2,
        float a_pitch_deg_s2,
        Protocol protocol
    ) {
        if (protocol == Protocol::Legacy18) {
            return encode(yaw_deg, pitch_deg, fire);
        }
        std::vector<uint8_t> out;
        out.reserve(kFrameSizeVa);
        put16(out, kPayloadSizeVa);           // (2+8) + (2+4) + (2+8) + (2+8)
        put16(out, kGimbalId);
        put_f32(out, yaw_deg);
        put_f32(out, pitch_deg);
        put16(out, kShootId);
        put_i32(out, fire ? 1 : 0);
        put16(out, kVelocityId);
        put_f32(out, v_yaw_deg_s);
        put_f32(out, v_pitch_deg_s);
        put16(out, kAccelerationId);
        put_f32(out, a_yaw_deg_s2);
        put_f32(out, a_pitch_deg_s2);
        return out;
    }

    static std::vector<uint8_t> encode_hold(
        float yaw_deg,
        float pitch_deg,
        Protocol protocol = Protocol::Legacy18
    ) {
        // Firmware uses an all-zero payload as the only idle marker. Preserve
        // hold semantics at the exact origin with a mechanically negligible nudge.
        if (yaw_deg == 0.0f && pitch_deg == 0.0f) yaw_deg = kZeroHoldNudgeDeg;
        return encode(yaw_deg, pitch_deg, false, 0.0f, 0.0f, 0.0f, 0.0f, protocol);
    }

    // 仅在尚未产生任何有效角度时使用。已锁定过目标后应使用 encode_hold，
    // 避免短暂丢帧在视觉/遥控模式之间反复切换。
    static std::vector<uint8_t> encode_idle(Protocol protocol = Protocol::Legacy18) {
        return encode(0.0f, 0.0f, false, 0.0f, 0.0f, 0.0f, 0.0f, protocol);
    }

private:
    static void put16(std::vector<uint8_t>& b, int16_t v) {
        b.push_back(static_cast<uint8_t>(v & 0xFF));
        b.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    }
    static void put_u32(std::vector<uint8_t>& b, uint32_t v) {
        for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
    }
    static void put_f32(std::vector<uint8_t>& b, float v) {
        uint32_t u; std::memcpy(&u, &v, sizeof(u)); put_u32(b, u);
    }
    static void put_i32(std::vector<uint8_t>& b, int32_t v) {
        put_u32(b, static_cast<uint32_t>(v));
    }
};
} // namespace awakening

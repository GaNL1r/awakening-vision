#include "utils/utils.hpp"

#include <climits>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using awakening::utils::clip_rect_to_image;
using awakening::utils::expand_and_clip_rect;
using awakening::utils::is_valid_roi;
using awakening::utils::safe_bounding_rect;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error("TEST FAILED: " + message);
    }
}

void require_clipped_valid(const cv::Rect& rect, const cv::Size& image_size) {
    const cv::Rect clipped = clip_rect_to_image(rect, image_size);
    if (!clipped.empty()) {
        require(is_valid_roi(clipped, image_size), "non-empty clipped ROI must be valid");
    }
}

void test_clip_rect_to_image() {
    const cv::Size image_size(1440, 1080);

    const cv::Rect coredump_rect(INT_MAX - 76, INT_MAX - 76, 153, 153);
    const cv::Rect coredump_clipped = clip_rect_to_image(coredump_rect, image_size);
    require(coredump_clipped.empty(), "coredump ROI must clip to an empty rect");
    require(
        coredump_clipped.width == 0 && coredump_clipped.height == 0,
        "coredump ROI must have zero width and height"
    );
    require(!is_valid_roi(coredump_clipped, image_size), "empty coredump ROI is invalid");

    require(
        clip_rect_to_image(cv::Rect(INT_MIN, 0, 100, 100), image_size).empty(),
        "INT_MIN origin must clip to empty"
    );
    require(
        clip_rect_to_image(cv::Rect(INT_MAX, INT_MAX, 10, 10), image_size).empty(),
        "INT_MAX origin must clip to empty"
    );
    require(
        clip_rect_to_image(cv::Rect(10, 10, -5, 20), image_size).empty(),
        "negative width must clip to empty"
    );
    require(
        clip_rect_to_image(cv::Rect(10, 10, 20, -5), image_size).empty(),
        "negative height must clip to empty"
    );
    require(
        clip_rect_to_image(cv::Rect(INT_MIN, 0, INT_MAX, 10), image_size).empty(),
        "overflowing right edge must clip to empty"
    );
    require(
        clip_rect_to_image(cv::Rect(0, 0, 10, 10), cv::Size(0, 1080)).empty(),
        "invalid image width must clip to empty"
    );

    const cv::Rect partial = clip_rect_to_image(cv::Rect(1400, 1000, 100, 100), image_size);
    require(partial == cv::Rect(1400, 1000, 40, 80), "partial ROI clip is incorrect");
    require(is_valid_roi(partial, image_size), "partial clipped ROI must be valid");

    const cv::Rect encompassing =
        clip_rect_to_image(cv::Rect(-10, -10, INT_MAX, INT_MAX), image_size);
    require(encompassing == cv::Rect(0, 0, 1440, 1080), "encompassing ROI must be full image");
    require_clipped_valid(encompassing, image_size);
}

void test_expand_and_clip_rect() {
    const cv::Size image_size(1440, 1080);

    require(
        expand_and_clip_rect(cv::Rect(INT_MAX - 76, INT_MAX - 76, 153, 153), 2.0, image_size)
            .empty(),
        "coredump-style expanded ROI must be empty"
    );
    require(
        expand_and_clip_rect(cv::Rect(INT_MIN, 0, 100, 100), 2.0, image_size).empty(),
        "INT_MIN expanded ROI must be empty"
    );
    require(
        expand_and_clip_rect(cv::Rect(10, 10, 0, 20), 2.0, image_size).empty(),
        "zero-width expanded ROI must be empty"
    );
    require(
        expand_and_clip_rect(cv::Rect(10, 10, -5, 20), 2.0, image_size).empty(),
        "negative-size expanded ROI must be empty"
    );
    require(
        expand_and_clip_rect(cv::Rect(10, 10, 20, 20), std::numeric_limits<double>::quiet_NaN(), image_size)
            .empty(),
        "NaN expansion ratio must be empty"
    );
    require(
        expand_and_clip_rect(cv::Rect(10, 10, 20, 20), std::numeric_limits<double>::infinity(), image_size)
            .empty(),
        "infinite expansion ratio must be empty"
    );

    const cv::Rect expanded =
        expand_and_clip_rect(cv::Rect(-100, -100, 200, 200), 2.0, image_size);
    require(expanded == cv::Rect(0, 0, 200, 200), "partially off-edge expansion is incorrect");
    require(is_valid_roi(expanded, image_size), "expanded partially off-edge ROI must be valid");

    const cv::Rect huge_width =
        expand_and_clip_rect(cv::Rect(-10, -10, INT_MAX, INT_MAX), 1.5, image_size);
    require(huge_width == cv::Rect(0, 0, 1440, 1080), "huge-width expansion must clip to image");
    require_clipped_valid(huge_width, image_size);

    const cv::Rect2f expanded_float =
        expand_and_clip_rect(cv::Rect2f(-10.5f, -5.25f, 20.0f, 10.0f), 1.5, image_size);
    require(expanded_float.width > 0.0f && expanded_float.height > 0.0f, "Rect2f expansion failed");
}

void test_safe_bounding_rect() {
    const cv::Size image_size(1440, 1080);

    require(safe_bounding_rect({}, image_size).empty(), "empty point list must be empty");

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    require(
        safe_bounding_rect({ { nan, 10.0f }, { 10.0f, inf }, { -inf, 20.0f } }, image_size).empty(),
        "non-finite points must be ignored and yield an empty rect"
    );
    require(
        safe_bounding_rect({ { -1768624.1f, -3548462.8f } }, image_size).empty(),
        "distant negative point must have no image intersection"
    );
    require(
        safe_bounding_rect({ { 1.0e12f, 1.0e12f } }, image_size).empty(),
        "large positive point must have no image intersection"
    );
    require(
        safe_bounding_rect({ { -1.0e12f, -1.0e12f } }, image_size).empty(),
        "large negative point must have no image intersection"
    );

    const std::vector<cv::Point2f> normal = { { 100.2f, 50.8f }, { 200.1f, 120.2f } };
    require(
        safe_bounding_rect(normal, image_size) == cv::Rect(100, 50, 101, 71),
        "normal bounding rect is incorrect"
    );

    const std::vector<cv::Point2f> half_off_edge = { { -20.0f, 10.0f }, { 30.0f, 50.0f } };
    const cv::Rect half_off_rect = safe_bounding_rect(half_off_edge, image_size);
    require(half_off_rect == cv::Rect(-20, 10, 50, 40), "half-off-edge bounds are incorrect");
    require(
        clip_rect_to_image(half_off_rect, image_size) == cv::Rect(0, 10, 30, 40),
        "half-off-edge ROI clip is incorrect"
    );

    const cv::Rect zero_margin_rect = safe_bounding_rect(half_off_edge, image_size, 0.0);
    require(
        zero_margin_rect == cv::Rect(0, 10, 30, 40),
        "zero-margin bounds must be clamped to the image"
    );

    const std::vector<cv::Point2f> mixed = {
        { -1.0e12f, -1.0e12f },
        { 100.0f, 100.0f },
        { 300.0f, 300.0f },
        { 1.0e12f, 1.0e12f },
        { nan, 50.0f },
    };
    const cv::Rect mixed_rect = safe_bounding_rect(mixed, image_size);
    require(!mixed_rect.empty(), "mixed finite points must produce a non-empty rect");
    require_clipped_valid(mixed_rect, image_size);

    const std::vector<cv::Point2f> mixed_near_camera = {
        { -1768624.1f, -3548462.8f },
        { 100.0f, 100.0f },
        { 1.0e12f, 1.0e12f },
    };
    const cv::Rect near_camera_rect = safe_bounding_rect(mixed_near_camera, image_size);
    require(!near_camera_rect.empty(), "near-camera mixed points must produce a rect");
    require_clipped_valid(near_camera_rect, image_size);

    const cv::Rect enormous_margin =
        safe_bounding_rect(normal, image_size, std::numeric_limits<double>::max());
    require_clipped_valid(enormous_margin, image_size);
}

} // namespace

int main() {
    try {
        test_clip_rect_to_image();
        test_expand_and_clip_rect();
        test_safe_bounding_rect();
        std::cout << "PASS: roi_safety_test\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

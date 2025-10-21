// kalman_tracker.cpp
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "opencv2/video/tracking.hpp"

namespace py = pybind11;

class KalmanPointTracker
{
public:
    KalmanPointTracker(float x, float y)
    {
        kf.init(4, 2);

        // State transition matrix (constant velocity model)
        kf.transitionMatrix = (cv::Mat_<float>(4, 4) << 1, 0, 1, 0,
                               0, 1, 0, 1,
                               0, 0, 1, 0,
                               0, 0, 0, 1);

        // Measurement matrix (we only observe position, not velocity)
        kf.measurementMatrix = (cv::Mat_<float>(2, 4) << 1, 0, 0, 0,
                                0, 1, 0, 0);

        // Process noise covariance (how much we trust our model)
        kf.processNoiseCov = (cv::Mat_<float>(4, 4) << 0.1, 0, 0, 0,
                              0, 0.1, 0, 0,
                              0, 0, 0.1, 0,
                              0, 0, 0, 0.1);

        // Measurement noise covariance (how much we trust our measurements)
        kf.measurementNoiseCov = (cv::Mat_<float>(2, 2) << 10, 0,
                                  0, 10);

        // Error covariance matrix (initial uncertainty)
        kf.errorCovPost = (cv::Mat_<float>(4, 4) << 100, 0, 0, 0,
                           0, 100, 0, 0,
                           0, 0, 100, 0,
                           0, 0, 0, 100);

        measurement = cv::Mat::zeros(2, 1, CV_32F);

        // Initialize state: [x, y, vx, vy]
        kf.statePre.at<float>(0) = x;
        kf.statePre.at<float>(1) = y;
        kf.statePre.at<float>(2) = 0; // initial velocity x
        kf.statePre.at<float>(3) = 0; // initial velocity y

        // Copy to statePost for first prediction
        kf.statePost = kf.statePre.clone();
    }

    py::tuple predict()
    {
        cv::Mat pred = kf.predict();
        // The predict() method automatically updates statePre, so we're good
        return py::make_tuple(pred.at<float>(0), pred.at<float>(1));
    }

    py::tuple update(float x, float y)
    {
        measurement.at<float>(0) = x;
        measurement.at<float>(1) = y;
        cv::Mat est = kf.correct(measurement);
        // The correct() method automatically updates statePost, so we're good
        return py::make_tuple(est.at<float>(0), est.at<float>(1));
    }

private:
    cv::KalmanFilter kf;
    cv::Mat measurement;
};

PYBIND11_MODULE(kalman_cpp, m)
{
    py::class_<KalmanPointTracker>(m, "KalmanPointTracker")
        .def(py::init<float, float>())
        .def("predict", &KalmanPointTracker::predict)
        .def("update", &KalmanPointTracker::update);
}

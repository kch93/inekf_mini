#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <cmath>
#include <sstream>

#include "inekf_mini/contact_aided_inekf.h"
#include "inEKF_mini/cassie_kinematics.h"

// colcon build --base-paths src --packages-select inEKF_mini --cmake-args -DCMAKE_BUILD_TYPE=Release
// source install/setup.bash
// ros2 run inEKF_mini cassie_inekf_app      (要在 workspace 根目錄執行：資料路徑是相對路徑)

using namespace inekf;

struct InEKFData {
    double t;
    Eigen::Vector3d gyro, acc;
    Eigen::VectorXd enc;
    Eigen::Vector2i contact;
};

// 輔助函式：一次讀完 CSV 減少 I/O 中斷
std::vector<InEKFData> preloadData(const std::string& root) {
    std::vector<InEKFData> data_stream;
    std::ifstream f_t(root + "data/time.csv"), f_g(root + "data/imu_gyro.csv"), f_a(root + "data/imu_acc.csv");
    std::ifstream f_e(root + "data/encoders.csv"), f_c(root + "data/contact.csv");
    
    auto getLineVec = [](std::ifstream& f) -> std::vector<double> {
        std::string line;
        if (!std::getline(f, line)) return {};
        std::stringstream ss(line);
        std::vector<double> v;
        std::string s;
        while (std::getline(ss, s, ',')) v.push_back(std::stod(s));
        return v;
    };

    while (f_t.peek() != EOF) {
        auto tv = getLineVec(f_t); if (tv.empty()) break;
        auto gv = getLineVec(f_g);
        auto av = getLineVec(f_a);
        auto ev = getLineVec(f_e);
        auto cv = getLineVec(f_c);

        InEKFData d;
        d.t = tv[0];
        d.gyro = Eigen::Vector3d(gv[0], gv[1], gv[2]);
        d.acc = Eigen::Vector3d(av[0], av[1], av[2]);
        d.enc = Eigen::Map<Eigen::VectorXd>(ev.data(), ev.size());
        d.contact = Eigen::Vector2i((int)cv[0], (int)cv[1]);
        data_stream.push_back(d);
    }
    return data_stream;
}

int main() {
    std::string root_path = "src/inEKF_mini/";
    std::cout << "[INFO] 正在預載入數據..." << std::endl;
    auto data_stream = preloadData(root_path);
    if (data_stream.empty()) { std::cerr << "載入失敗！" << std::endl; return 1; }

    // 2. 初始化
    ContactAidedInEKF::Config config;
    config.frame = FrameType::World;
    config.error = ErrorType::RightInvariant;
    config.state.bias_estimate_enable = true;
    config.state.R_imu_in_base << 1, 0, 0, 0, -1, 0, 0, 0, -1;  // Cassie 的 IMU 上下顛倒裝
    config.state.p_imu_in_base << 0, 0, 0;
    config.contact_velocity_std = std::sqrt(1e-5);              // 腳底接觸點的隨機遊走
    ContactAidedInEKF filter(2, config);                         // 左腳、右腳
    filter.setState(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), Eigen::Vector3d(0, 0, 1));

    CassieKinematics kinematics(root_path + "cassie_description/urdf/cassie.urdf");
    constexpr double kZuptSpeed = 0.65;  // 腳速度低於這個值就當作靜止接觸 [m/s]

    // // 3. 準備結果緩衝區 (避免迴圈內寫入檔案)
    std::stringstream res_ss;
    res_ss << "p_x,p_y,p_z,v_x,v_y,v_z,r11,r12,r13,r21,r22,r23,r31,r32,r33\n";
    std::stringstream zupt_ss;
    zupt_ss << "t,left_zupt,right_zupt,left_gt,right_gt,left_vel_norm,right_vel_norm\n";

    double last_t = data_stream[0].t;
    std::cout << "[START] 狀態估測開始運行..." << std::endl;
    auto start_time = std::chrono::high_resolution_clock::now();

    // 4. 主循環 (純計算模式)
    for (size_t step = 0; step < data_stream.size(); ++step) {
        const auto& data = data_stream[step];
        double dt = (step == 0) ? 0.0005 : (data.t - last_t);
        last_t = data.t;

        // A. 傳播與修正
        filter.propagate(data.gyro, data.acc, dt);

        // 自己判定接觸(ZUPT)
        Eigen::VectorXd dq = Eigen::VectorXd::Zero(data.enc.size());
        if (step > 0 && dt > 0) {
            Eigen::VectorXd dq_candidate = (data.enc - data_stream[step - 1].enc) / dt;
            // 差分太大代表 encoder 還沒穩定，直接給零
            if (dq_candidate.norm() < 50.0) {
                dq = dq_candidate;
            }
        }

        const auto feet = kinematics.compute(data.enc, dq, filter.bodyVelocity(), filter.angularVelocity(data.gyro));
        std::vector<ContactMeasurement> contacts(2);
        for (int i = 0; i < 2; ++i) {
            contacts[i].active = feet[i].speed < kZuptSpeed;   // 改用資料裡的接觸旗標：data.contact[i] > 0
            contacts[i].position = feet[i].position;
            contacts[i].covariance = feet[i].covariance;
        }

        zupt_ss << data.t << ","
        << (int)contacts[0].active << ","
        << (int)contacts[1].active << ","
        << data.contact[0] << ","
        << data.contact[1] << ","
        << feet[0].speed << ","
        << feet[1].speed << "\n";

        filter.correctContacts(contacts);

        // B. 緩衝結果
        if (step % 1 == 0) { // 可以調整儲存頻率
            const Eigen::Vector3d p = filter.position();
            const Eigen::Vector3d v = filter.velocity();
            const Eigen::Matrix3d R = filter.rotation();
            res_ss << p.x() << "," << p.y() << "," << p.z() << ","
                   << v.x() << "," << v.y() << "," << v.z() << ","
                   << R(0,0) << "," << R(0,1) << "," << R(0,2) << ","
                   << R(1,0) << "," << R(1,1) << "," << R(1,2) << ","
                   << R(2,0) << "," << R(2,1) << "," << R(2,2) << "\n";
        }

        if (step % 1000 == 0) {
            std::cout << "\r處理中: " << (step * 100 / data_stream.size()) << "%" << std::flush;
        }
    }
    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end_time - start_time;

    std::cout << "\n[DONE] 處理完成！" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "總處理時間: " << diff.count() << " 秒" << std::endl;
    std::cout << "數據總時長: " << data_stream.back().t - data_stream.front().t << " 秒" << std::endl;
    std::cout << "實時率 (RTF): " << diff.count() / (data_stream.back().t - data_stream.front().t) << " (越小越快)" << std::endl;
    std::cout << "========================================" << std::endl;

    // 寫入 CSV
    std::cout << "\n[INFO] 正在將結果寫入 CSV..." << std::endl;
    std::ofstream res_file(root_path + "src/inekf_result.csv");
    res_file << res_ss.str();
    std::cout << "\n[INFO] 結果已寫入 CSV" << std::endl;
    res_file.close();

    std::ofstream zupt_file(root_path + "src/zupt_result.csv");
    zupt_file << zupt_ss.str();
    zupt_file.close();
    std::cout << "[INFO] ZUPT 結果已寫入 zupt_result.csv" << std::endl;

    return 0;
}
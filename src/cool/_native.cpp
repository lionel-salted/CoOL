#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

using Matrix = std::vector<double>;

static Matrix copy_matrix(const py::array_t<double, py::array::c_style | py::array::forcecast>& arr, ssize_t& rows, ssize_t& cols) {
    auto b = arr.request();
    if (b.ndim == 1) {
        rows = b.shape[0];
        cols = 1;
    } else if (b.ndim == 2) {
        rows = b.shape[0];
        cols = b.shape[1];
    } else {
        throw std::runtime_error("Expected a 1D or 2D array");
    }
    const auto* ptr = static_cast<const double*>(b.ptr);
    return Matrix(ptr, ptr + rows * cols);
}

static std::vector<double> copy_vector(const py::array_t<double, py::array::c_style | py::array::forcecast>& arr) {
    auto b = arr.request();
    const auto* ptr = static_cast<const double*>(b.ptr);
    ssize_t size = 1;
    for (auto dim : b.shape) {
        size *= dim;
    }
    return std::vector<double>(ptr, ptr + size);
}

static py::array_t<double> to_array(const Matrix& data, ssize_t rows, ssize_t cols) {
    auto arr = py::array_t<double>({rows, cols});
    auto b = arr.request();
    std::copy(data.begin(), data.end(), static_cast<double*>(b.ptr));
    return arr;
}

static py::array_t<double> to_vector_array(const std::vector<double>& data) {
    auto arr = py::array_t<double>({static_cast<ssize_t>(data.size())});
    auto b = arr.request();
    std::copy(data.begin(), data.end(), static_cast<double*>(b.ptr));
    return arr;
}

static double& at(Matrix& m, ssize_t cols, ssize_t row, ssize_t col) {
    return m[row * cols + col];
}

static double at_const(const Matrix& m, ssize_t cols, ssize_t row, ssize_t col) {
    return m[row * cols + col];
}

py::array_t<double> rcpprelu(const py::array_t<double, py::array::c_style | py::array::forcecast>& x) {
    auto b = x.request();
    auto out = py::array_t<double>(b.shape);
    auto ob = out.request();
    const auto* in = static_cast<const double*>(b.ptr);
    auto* dst = static_cast<double*>(ob.ptr);
    ssize_t size = 1;
    for (auto dim : b.shape) {
        size *= dim;
    }
    for (ssize_t i = 0; i < size; ++i) {
        dst[i] = std::max(in[i], 0.0);
    }
    return out;
}

py::array_t<double> rcpprelu_neg(const py::array_t<double, py::array::c_style | py::array::forcecast>& x) {
    auto b = x.request();
    auto out = py::array_t<double>(b.shape);
    auto ob = out.request();
    const auto* in = static_cast<const double*>(b.ptr);
    auto* dst = static_cast<double*>(ob.ptr);
    ssize_t size = 1;
    for (auto dim : b.shape) {
        size *= dim;
    }
    for (ssize_t i = 0; i < size; ++i) {
        dst[i] = std::min(in[i], 0.0);
    }
    return out;
}

py::dict cpp_train_network_relu(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& x_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& y_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& c_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& testx_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& testy_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& testc_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& W1_input,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& B1_input,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& W2_input,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& B2_input,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& C2_input,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& ipw_arr,
    double lr,
    int maxepochs,
    double input_parameter_reg,
    int drop_out,
    double fix_baseline_risk
) {
    ssize_t nsamples = 0;
    ssize_t nfeatures = 0;
    Matrix x = copy_matrix(x_arr, nsamples, nfeatures);
    ssize_t test_rows = 0;
    ssize_t test_cols = 0;
    Matrix testx = copy_matrix(testx_arr, test_rows, test_cols);
    std::vector<double> y = copy_vector(y_arr);
    std::vector<double> c = copy_vector(c_arr);
    std::vector<double> testy = copy_vector(testy_arr);
    std::vector<double> testc = copy_vector(testc_arr);
    std::vector<double> ipw = copy_vector(ipw_arr);

    ssize_t W1_rows = 0;
    ssize_t hidden = 0;
    Matrix W1 = copy_matrix(W1_input, W1_rows, hidden);
    ssize_t B1_rows = 0;
    ssize_t B1_cols = 0;
    Matrix B1 = copy_matrix(B1_input, B1_rows, B1_cols);
    ssize_t W2_rows = 0;
    ssize_t W2_cols = 0;
    Matrix W2 = copy_matrix(W2_input, W2_rows, W2_cols);
    ssize_t B2_rows = 0;
    ssize_t B2_cols = 0;
    Matrix B2 = copy_matrix(B2_input, B2_rows, B2_cols);
    ssize_t C2_rows = 0;
    ssize_t C2_cols = 0;
    Matrix C2 = copy_matrix(C2_input, C2_rows, C2_cols);

    if (fix_baseline_risk >= 0.0) {
        B2[0] = fix_baseline_risk;
    }

    Matrix W1_previous_step = W1;
    std::vector<double> trainperf(maxepochs);
    std::vector<double> testperf(maxepochs);
    std::vector<double> trainweights(maxepochs);
    std::vector<double> baseline_risks(maxepochs);
    std::vector<int> index(nsamples);
    std::iota(index.begin(), index.end(), 0);
    std::mt19937 rng(std::random_device{}());
    double mean_y = std::accumulate(y.begin(), y.end(), 0.0) / static_cast<double>(nsamples);
    bool sparse_data = false;

    std::cout << "CoOL" << std::endl;

    for (int epoch = 0; epoch < maxepochs; ++epoch) {
        std::shuffle(index.begin(), index.end(), rng);
        for (int row : index) {
            std::vector<double> h(hidden, 0.0);
            for (ssize_t j = 0; j < hidden; ++j) {
                double value = at_const(B1, hidden, 0, j);
                for (ssize_t g = 0; g < nfeatures; ++g) {
                    value += at_const(x, nfeatures, row, g) * at_const(W1, hidden, g, j);
                }
                h[j] = std::max(value, 0.0);
            }

            double out = B2[0] + c[row] * C2[0];
            for (ssize_t j = 0; j < hidden; ++j) {
                out += h[j] * at_const(W2, 1, j, 0);
            }
            out = std::max(out, 0.0);
            double E_outO = -(y[row] - out);

            for (ssize_t g = 0; g < nfeatures; ++g) {
                for (ssize_t j = 0; j < hidden; ++j) {
                    double gate = at_const(W2, 1, j, 0) * (h[j] > 0.0 ? 1.0 : 0.0);
                    if (drop_out == 1) {
                        gate *= (at_const(W1, hidden, g, j) > 0.0 ? 1.0 : 0.0);
                    }
                    double update = at_const(W1, hidden, g, j)
                        - ipw[row] * lr * E_outO * gate * at_const(x, nfeatures, row, g)
                        - ipw[row] * lr * input_parameter_reg;
                    at(W1, hidden, g, j) = std::max(update, 0.0);
                }
            }

            for (ssize_t j = 0; j < hidden; ++j) {
                double update = at_const(B1, hidden, 0, j)
                    - ipw[row] * lr * E_outO * at_const(W2, 1, j, 0) * (h[j] > 0.0 ? 1.0 : 0.0);
                at(B1, hidden, 0, j) = std::min(update, 0.0);
            }

            if (fix_baseline_risk < 0.0) {
                B2[0] = std::max(B2[0] - ipw[row] * lr / 10.0 * E_outO, 0.0);
                C2[0] = std::max(C2[0] - ipw[row] * lr / 10.0 * E_outO * c[row], 0.0);
            }
        }

        auto performance = [&](const Matrix& data, ssize_t rows, ssize_t cols, const std::vector<double>& target, const std::vector<double>& covariate) {
            double total = 0.0;
            for (ssize_t row = 0; row < rows; ++row) {
                double pred = B2[0] + C2[0] * covariate[row];
                for (ssize_t j = 0; j < hidden; ++j) {
                    double h = at_const(B1, hidden, 0, j);
                    for (ssize_t g = 0; g < cols; ++g) {
                        h += at_const(data, cols, row, g) * at_const(W1, hidden, g, j);
                    }
                    pred += std::max(h, 0.0) * at_const(W2, 1, j, 0);
                }
                pred = std::max(pred, 0.0);
                double diff = target[row] - pred;
                total += diff * diff;
            }
            return 0.5 * total / static_cast<double>(nsamples);
        };

        trainperf[epoch] = performance(x, nsamples, nfeatures, y, c);
        testperf[epoch] = performance(testx, test_rows, test_cols, testy, testc);

        double mean_w_diff = 0.0;
        for (ssize_t i = 0; i < static_cast<ssize_t>(W1.size()); ++i) {
            double diff = W1[i] - W1_previous_step[i];
            mean_w_diff += diff * diff;
        }
        trainweights[epoch] = mean_w_diff / static_cast<double>(W1.size());
        W1_previous_step = W1;
        baseline_risks[epoch] = B2[0];
        sparse_data = sparse_data || B2[0] == 0.0;

        if (epoch % 10 == 0) {
            std::cout << epoch << " epochs: Train performance of " << trainperf[epoch]
                      << ". Baseline risk estimated to " << B2[0] << "." << std::endl;
            if (B2[0] > mean_y) {
                std::cout << "Warning: The baseline risk (" << B2[0] << ") is higher than mean(Y) ("
                          << mean_y << ")! Consider reducing the regularisation of the input parameters." << std::endl;
            }
            if (sparse_data) {
                std::cout << "Warning: The baseline risk (" << B2[0]
                          << ") has at one time been estimated to zero. Data may be too sparse." << std::endl;
            }
        }
    }

    py::dict result;
    result["W1"] = to_array(W1, nfeatures, hidden);
    result["B1"] = to_array(B1, 1, hidden);
    result["W2"] = to_array(W2, hidden, 1);
    result["B2"] = to_array(B2, 1, 1);
    result["C2"] = to_array(C2, 1, 1);
    result["train_performance"] = to_vector_array(trainperf);
    result["test_performance"] = to_vector_array(testperf);
    result["weight_performance"] = to_vector_array(trainweights);
    result["baseline_risk_monitor"] = to_vector_array(baseline_risks);
    result["epochs"] = maxepochs;
    result["best_epoch"] = py::none();
    return result;
}

PYBIND11_MODULE(_native, m) {
    m.doc() = "Native C++ training kernel for the CoOL Python package";
    m.def("rcpprelu", &rcpprelu);
    m.def("rcpprelu_neg", &rcpprelu_neg);
    m.def("cpp_train_network_relu", &cpp_train_network_relu);
}


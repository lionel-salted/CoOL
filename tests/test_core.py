import numpy as np

import cool


def test_working_example_and_encoding_shapes():
    data = cool.working_example(50, random_state=1)
    encoded = cool.binary_encode_exposure_data(data.drop(columns=["Y"]))
    assert data.shape == (50, 4)
    assert encoded.shape[0] == 50
    assert set(np.unique(encoded.to_numpy())).issubset({0.0, 1.0})


def test_train_predict_and_lrp_without_native():
    data = cool.working_example(40, random_state=2)
    y = data["Y"].to_numpy()
    x = cool.binary_encode_exposure_data(data.drop(columns=["Y"]))
    model = cool.initiate_neural_network(x.shape[1], y, hidden=3, random_state=3)
    model = cool.train_neural_network(
        x,
        y,
        x,
        y,
        model,
        lr=1e-4,
        epochs=4,
        patience=10,
        monitor=False,
        plot_and_evaluation_frequency=2,
        input_parameter_reg=1e-3,
        batch_size=1,
        progress_bar=False,
        random_state=4,
        use_native=False,
    )
    pred = cool.predict_risks(x, model)
    risk_contrib = cool.layerwise_relevance_propagation(x, model)
    assert pred.shape == (40,)
    assert risk_contrib.shape == (40, x.shape[1] + 1)
    assert np.all(pred >= 0)


def test_train_with_native_extension():
    data = cool.working_example(25, random_state=5)
    y = data["Y"].to_numpy()
    x = cool.binary_encode_exposure_data(data.drop(columns=["Y"]))
    model = cool.initiate_neural_network(x.shape[1], y, hidden=2, random_state=6)
    model = cool.train_neural_network(
        x,
        y,
        x,
        y,
        model,
        lr=1e-4,
        epochs=2,
        patience=5,
        monitor=False,
        plot_and_evaluation_frequency=2,
        input_parameter_reg=1e-3,
        batch_size=1,
        progress_bar=False,
        use_native=True,
    )
    assert model.W1.shape == (x.shape[1], 2)
    assert model.train_performance.shape == (2,)
    assert cool.predict_risks(x, model).shape == (25,)


def test_train_with_minibatches():
    data = cool.working_example(48, random_state=7)
    y = data["Y"].to_numpy()
    x = cool.binary_encode_exposure_data(data.drop(columns=["Y"]))
    model = cool.initiate_neural_network(x.shape[1], y, hidden=3, random_state=8)
    model = cool.train_neural_network(
        x,
        y,
        x,
        y,
        model,
        lr=1e-4,
        epochs=4,
        patience=10,
        monitor=False,
        plot_and_evaluation_frequency=2,
        input_parameter_reg=1e-3,
        batch_size=8,
        progress_bar=False,
        random_state=9,
        use_native=True,
    )
    assert model.W1.shape == (x.shape[1], 3)
    assert model.train_performance.shape == (4,)
    assert np.all(cool.predict_risks(x, model) >= 0)

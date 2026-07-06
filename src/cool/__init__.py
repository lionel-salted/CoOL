"""Python port of the CoOL R package."""

from .core import (
    CoOLModel,
    auc,
    binary_encode_exposure_data,
    calibration_plot,
    complex_simulation,
    confounding_simulation,
    common_simulation,
    cpp_train_network_relu,
    dendrogram,
    individual_effects_matrix,
    initiate_neural_network,
    layerwise_relevance_propagation,
    mean_risk_contributions_by_sub_group,
    mediation_simulation,
    number_of_sub_groups,
    plot_neural_network,
    predict_risks,
    prevalence_and_mean_risk_plot,
    random,
    relu,
    relu_neg,
    sub_groups,
    sum_of_individual_effects,
    train_neural_network,
    visualised_mean_risk_contributions,
    visualised_mean_risk_contributions_legend,
    working_example,
)

CoOL_0_working_example = working_example
CoOL_0_binary_encode_exposure_data = binary_encode_exposure_data
CoOL_0_complex_simulation = complex_simulation
CoOL_0_common_simulation = common_simulation
CoOL_0_mediation_simulation = mediation_simulation
CoOL_0_confounding_simulation = confounding_simulation
CoOL_1_initiate_neural_network = initiate_neural_network
CoOL_2_train_neural_network = train_neural_network
CoOL_3_plot_neural_network = plot_neural_network
CoOL_4_predict_risks = predict_risks
CoOL_4_AUC = auc
CoOL_5_layerwise_relevance_propagation = layerwise_relevance_propagation
CoOL_6_number_of_sub_groups = number_of_sub_groups
CoOL_6_dendrogram = dendrogram
CoOL_6_sub_groups = sub_groups
CoOL_6_calibration_plot = calibration_plot
CoOL_6_sum_of_individual_effects = sum_of_individual_effects
CoOL_6_individual_effects_matrix = individual_effects_matrix
CoOL_7_prevalence_and_mean_risk_plot = prevalence_and_mean_risk_plot
CoOL_8_mean_risk_contributions_by_sub_group = mean_risk_contributions_by_sub_group
CoOL_9_visualised_mean_risk_contributions = visualised_mean_risk_contributions
CoOL_9_visualised_mean_risk_contributions_legend = visualised_mean_risk_contributions_legend
rcpprelu = relu
rcpprelu_neg = relu_neg

__all__ = [
    "CoOLModel",
    "random",
    "relu",
    "relu_neg",
    "working_example",
    "binary_encode_exposure_data",
    "initiate_neural_network",
    "train_neural_network",
    "plot_neural_network",
    "predict_risks",
    "auc",
    "layerwise_relevance_propagation",
    "number_of_sub_groups",
    "dendrogram",
    "sub_groups",
    "calibration_plot",
    "prevalence_and_mean_risk_plot",
    "mean_risk_contributions_by_sub_group",
    "visualised_mean_risk_contributions",
    "visualised_mean_risk_contributions_legend",
    "sum_of_individual_effects",
    "individual_effects_matrix",
    "common_simulation",
    "complex_simulation",
    "mediation_simulation",
    "confounding_simulation",
    "cpp_train_network_relu",
]

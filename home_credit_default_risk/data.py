import os
import yaml


class DataConfig:
    """Configuration centralisée des données et hyperparamètres."""
    _resource_dirpath = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
    _config_filepath = os.path.join(_resource_dirpath, "config.yaml")

    def __init__(self):
        with open(self._config_filepath, "r") as file:
            config = yaml.safe_load(file)
        for section in ("train", "predict", "model", "data"):
            if section not in config:
                raise KeyError(f"Section {section} absente de la configuration")
        self._parameters = config["model"]["param_distributions"]
        self._train_application = config["train"]["application"]
        self._predict_application = config["predict"]["prediction"]
        self._bureau = config["data"]["bureau"]
        self._bureau_balance = config["data"]["bureau_balance"]
        self._previous_application = config["data"]["previous_application"]
        self._installments_payments = config["data"].get("installments_payments", "installments_payments.csv")
        self._base_path = config["data"]["dir"]
        self._id_col = config["data"]["id_col"]
        self._target_col = config["data"]["target_col"]
        self._columns_application = config["data"]["columns_application"]

    @property
    def param_distributions(self): return self._parameters
    @property
    def id_col(self): return self._id_col
    @property
    def target_col(self): return self._target_col
    @property
    def columns_application(self): return self._columns_application

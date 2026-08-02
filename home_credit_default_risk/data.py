import os
import yaml



class DataConfig:
    """Retrieve information from the configuration files located in ./resources directory."""

    # Configuration filepaths
    _resource_dirpath = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../")
    )
    _config_filepath = os.path.join(_resource_dirpath, "config.yaml")
            
    
    def __init__(self):
        """Initialize data configuration."""
        self._prepare_functions_configuration()

    def _prepare_functions_configuration(self):
        """Load the functions configuration."""
        with open(self._config_filepath, "r") as file:
            config = yaml.safe_load(file)
            if 'train' not in config:
                raise(KeyError("train for training data configuration not found."))
            if 'predict' not in config:
                raise(KeyError("test data configuration not found."))
            if 'model' not in config:
                raise(KeyError("parameters fot modelisation data configuration not found."))
            if 'data' not in config:
                raise(KeyError("dataset paths  configuration not found."))
            self._parameters = config["model"]["param_distributions"]
            self._train_application = config["train"]["application"]
            self._predict_application = config["predict"]["prediction"]
            self._bureau = config["data"]["bureau"]
            self._bureau_balance = config["data"]["bureau_balance"]
            self._previous_application = config["data"]["previous_application"]
            self._base_path = config["data"]["dir"]
            self._id_col = config["data"]["id_col"]
            self._target_col = config["data"]["target_col"]
            self._columns_application = config["data"]["columns_application"]
                                                            

    @property
    def param_distributions(self):
        return self._parameters

    @property
    def id_col(self):
        return self._id_col

    @property
    def target_col(self):
        return self._target_col

    @property
    def columns_application(self):
        return self._columns_application

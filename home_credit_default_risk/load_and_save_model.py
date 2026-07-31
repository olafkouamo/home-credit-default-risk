import pickle
import os


def save_model(model, filepath_model):
    dirpath_model = os.path.dirname(filepath_model)
    if not os.path.exists(dirpath_model):
        os.makedirs(dirpath_model)

    with open(filepath_model, 'wb') as f:
        pickle.dump(model, f)


def load_model(filepath_model):
    with open(filepath_model, 'rb') as f:
        model_loaded = pickle.load(f)
    return model_loaded
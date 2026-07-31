from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import roc_auc_score, roc_curve
import xgboost as xgb


def train_and_evaluate_xgboost(X, y, features, param_distributions):
    """
    Splits the data, performs a quick hyperparameter search to find the best XGBoost model,
    and calculates the ROC-AUC score. Returns the trained model and the validation data for plotting.
    """
    # Prepare X and y
    X = X[features].copy()
    
    # Handle simple categoricals natively in XGBoost
    for col in X.select_dtypes(include=['object', 'category']).columns:
        X[col] = X[col].astype('category')
        
    # Split the data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Configure the base XGBClassifier
    base_model = xgb.XGBClassifier(
        enable_categorical=True, 
        random_state=42, 
        eval_metric='auc'
    )
    
    # Set up the Random Search
    # n_iter=3 keeps it fast for a live workshop (tries 3 random combinations)
    print("Searching for the best AI settings...")
    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=3,
        scoring='roc_auc',
        cv=3, # 3-fold cross-validation
        random_state=42,
        verbose=1 # Prints a short summary of the search process
    )
    
    # Train the model while searching for the best parameters
    random_search.fit(X_train, y_train)
    
    # Extract the absolute best model found during the search
    best_model = random_search.best_estimator_
    
    print(f"Best settings found: {random_search.best_params_}")
    
    # Get probabilities for ROC-AUC using the winning model
    y_pred_proba = best_model.predict_proba(X_val)[:, 1]
    auc_score = roc_auc_score(y_val, y_pred_proba)
    
    print(f"--> Validation ROC-AUC Score: {auc_score:.4f}")
    
    return best_model, y_val, y_pred_proba
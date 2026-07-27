import os
import sys
from dataclasses import dataclass

from catboost import CatBoostRegressor
#from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression

from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)

from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object,evaluate_models



@dataclass
class ModelTrainerConfig:
    trained_model_file_path=os.path.join("artifacts","model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config=ModelTrainerConfig()

    def initiate_model_trainer(self,train_array,test_array):
        try:
            logging.info("Split training and test input data")
            X_train,y_train,X_test,y_test=(
                train_array[:,:-1],
                train_array[:,-1],
                test_array[:,:-1],
                test_array[:,-1]
            )
            models = {
                "Random Forest": RandomForestRegressor(),
                "Decision Tree": DecisionTreeRegressor(),
                "Gradient Boosting": GradientBoostingRegressor(),
                "Linear Regression": LinearRegression(),
                "XGBRegressor": XGBRegressor(),
                "CatBoosting Regressor": CatBoostRegressor(verbose=False),
                "AdaBoost Regressor": AdaBoostRegressor(),
                #"KNeighborsRegressor": KNeighborsRegressor()
            }
            params = {
    "Decision Tree": {
        "criterion": ["squared_error"]
    },

    "Random Forest": {
        "n_estimators": [100]
    },

    "Gradient Boosting": {
        "learning_rate": [0.1],
        "subsample": [0.8],
        "n_estimators": [100]
    },

    "Linear Regression": {},

    "XGBRegressor": {
        "learning_rate": [0.1],
        "n_estimators": [100]
    },

    "CatBoosting Regressor": {
        "depth": [6],
        "learning_rate": [0.1],
        "iterations": [100]
    },

    "AdaBoost Regressor": {
        "learning_rate": [0.1],
        "n_estimators": [100]
    }
}

            model_report:dict=evaluate_models(X_train=X_train,y_train=y_train,X_test=X_test,y_test=y_test,
                                             models=models,param=params)
            
            ## To get best model score from dict
            best_model_score = max(sorted(model_report.values()))

            ## To get best model name from dict

            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]
            best_model = models[best_model_name]

           # if best_model_score < 0.6:
            #    try:
                   # raise CustomException("No best model found", sys.exc_info())
                #except CustomException as e:
                #    print(e)
            logging.info(f"Best found model on both training and testing dataset")

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            predicted=best_model.predict(X_test)

            r2_square = r2_score(y_test, predicted)
            return r2_square,best_model_name
            logging.info(f"Best found model on both training and testing dataset:", best_model_name, r2_square)


        except Exception as e:
            raise CustomException(e,sys)
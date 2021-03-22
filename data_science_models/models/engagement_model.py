from .discrete_time_engagement_model import DiscreteTimeEngagementModel

import pandas as pd


class EngagementModel:
    def __init__(self, columns: list, time_column: str = 'age', init_params=(1, 1, 1, 1)):
        self.init_params = init_params
        self.columns = columns
        self.models = self.__init_models()
        self.scale_factors = pd.Series({name: 1 for name in self.columns})
        self.time_column = time_column
        self.max_observed_ts = None

    def __init_models(self):
        return {name: DiscreteTimeEngagementModel(*self.init_params) for name in self.columns}

    def fit(self, data, weights=None):
        """
        Note: This fit function only currently works assuming one cohort of data is used with only one time series

        This is not a good design overall and will need to be addressed in the future
        """
        ts = data[self.time_column]

        scale_factors = data[self.columns].max().copy()

        max_observed_ts = max(ts)

        # Scale data for training sets
        train_data = data[self.columns] / scale_factors

        if weights is not None:
            weights = weights[ts > 0]

        self.models = {
            name: self.models[name].fit(ts[ts > 0], train_data[name][ts > 0], weights=weights)
            for name in train_data
        }
        self.scale_factors = scale_factors
        self.max_observed_ts = max_observed_ts

        return self

    def predict(self, ts):
        data = pd.DataFrame({name: self.models[name].activity_rate(ts) * self.scale_factors[name]
                             for name in self.models})
        data[self.time_column] = ts

        return data
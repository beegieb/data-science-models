from .discrete_time_engagement_model import DiscreteTimeRetentionModel

import pandas as pd


class DiscreteTimeLTVModel:
    model_names = ('engagement', 'first_payment', 'payment')

    def __init__(self, column_map: dict, time_column_name: str = 'age', init_params=(1, 1, 1, 1)):
        self.init_params = init_params
        self.models = self.__init_models()
        self.scale_factors = {name: 1 for name in self.model_names}
        self.column_names = [column_map[mn] for mn in self.model_names]
        self.time_column_name = time_column_name

    def __init_models(self):
        return {name: DiscreteTimeRetentionModel(*self.init_params) for name in self.model_names}

    def fit(self, data):
        """
        Note: This fit function only currently works assuming one cohort of data is used with only one time series

        This is not a good design overall and will need to be addressed in the future
        """
        ts = data[self.time_column_name]

        self.scale_factors = {
            name: data[col].max()
            for name, col in zip(self.model_names, self.column_names)
        }

        # TODO: Refactor this so that we don't have a dependency on specific column names when making these
        #       approximations. Or provide the nescessary documentation so users are aware of the current
        #       limitations
        self.scale_factors['arpau'] = (data['spend_usd'].sum() / data['n_login'].sum())
        self.scale_factors['arppu'] = (data['spend_usd'].sum() / data['n_paying_users'].sum()).mean()
        self.scale_factors['arpu'] = (data['spend_usd'].sum() / data['n_login'].max())

        # Scale data for training sets
        train_data = {
            name: data[col] / self.scale_factors[name]
            for name, col in zip(self.model_names, self.column_names)
        }

        self.models = {name: self.models[name].fit(ts[ts > 0], train_data[name][ts > 0]) for name in train_data}

        return self

    def predict(self, ts):
        data = pd.DataFrame({name: self.models[name].activity_rate(ts) * self.scale_factors[name]
                             for name in self.models})
        data['age'] = ts
        data['revenue_arpau'] = data['engagement'] * self.scale_factors['arpau']
        data['revenue_arppu'] = data['payment'] * self.scale_factors['arppu']

        return data
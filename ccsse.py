import random as rnd
from scipy.spatial import distance
import pandas as pd
from sklearn import preprocessing
import warnings
import numpy as np
import lingam
from lingam.utils import make_dot
from lingam.lim import LiM
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

# Used for ordering evaluations
class individual:
    def __init__(
        self, index, score, distance, num_changes, aval_norm, dist_norm, predict_proba
    ):
        self.index = index  # Indicates the instance's position in the dataframe
        self.score = score  # Indicates the score in relation to the proximity of the class boundary
        self.distance = distance  # Indicates the distance from the original instance
        self.num_changes = (
            num_changes  # Indicates the number of changes for class change
        )
        self.aval_norm = (
            aval_norm  # Indicates the final fitness with standardized metrics
        )
        self.dist_norm = dist_norm  # Indicates the normalized distance (distance and number of changes)
        self.predict_proba = predict_proba  # Indicates de individual's class

    def __repr__(self):
        return repr(
            (
                self.index,
                self.score,
                self.distance,
                self.num_changes,
                self.aval_norm,
                self.dist_norm,
                self.predict_proba,
            )
        )


class counter_change:
    def __init__(self, column, value):
        self.column = column
        self.value = value

    def __eq__(self, other):
        if self.column == other.column and self.value == other.value:
            return True
        else:
            return False

    def __repr__(self):
        return repr((self.column, self.value))


# Used to generate a random value in the mutation operation
class feature_range:
    def __init__(self, column, col_type, min_value, max_value):
        self.column = column
        self.col_type = col_type
        self.min_value = min_value
        self.max_value = max_value

    # Returns a random value to perform mutation operation
    def get_random_value(self):
        if (
            self.col_type == "int64"
            or self.col_type == "int"
            or self.col_type == "int16"
            or self.col_type == "int8"
            or (self.col_type == "uint8")
        ):
            value = rnd.randint(self.min_value, self.max_value)
        else:
            value = round(rnd.uniform(self.min_value, self.max_value), 2)
        return value

    # Checks if the attribute has only one value.
    def unique_value(self):
        if self.min_value != self.max_value:
            return False
        else:
            return True

    def __repr__(self):
        return repr((self.column, self.col_type, self.min_value, self.max_value))


class CSSE(object):

    def __init__(
        self,
        input_dataset,
        model,
        static_list=[],
        K=3,
        num_gen=30,
        pop_size=100,
        per_elit=0.1,
        cros_proba=0.8,
        mutation_proba=0.1,
        L1=1,
        L2=1,
    ):
        # User Options
        self.static_list = static_list  # List of static features
        self.K = K  # Number of counterfactuals desired
        # Model
        self.input_dataset = input_dataset
        self.model = model
        # GA Parameters
        self.num_gen = num_gen
        self.pop_size = pop_size
        self.per_elit = per_elit
        self.cros_proba = cros_proba
        self.mutation_proba = mutation_proba
        # Objective function parameters
        self.L1 = L1  # weight assigned the distance to the original instance
        self.L2 = (
            L2  # weight assigned the number of changes needed in the original instance
        )

    # Get which index in the SHAP corresponding to the current class
    def getBadClass(self):
        if self.current_class == self.model.classes_[0]:
            ind_cur_class = 0
        else:
            ind_cur_class = 1

        return ind_cur_class

    # Gets the valid values range for each feature
    def getFeaturesRange(self):
        features_range = []

        for i in range(0, self.input_dataset.columns.size):
            col_name = self.input_dataset.columns[i]
            col_type = self.input_dataset[col_name].dtype
            min_value = min(self.input_dataset[col_name])
            max_value = max(self.input_dataset[col_name])

            feature_range_ind = feature_range(col_name, col_type, min_value, max_value)
            features_range.append(feature_range_ind)

        return features_range

    def getMutationValue(self, currentValue, index, ind_feature_range):
        new_value = ind_feature_range.get_random_value()

        while currentValue == new_value:
            new_value = ind_feature_range.get_random_value()

        return new_value

    def equal(self, individual, population):
        aux = 0
        for i in range(1, len(population)):
            c = population.loc[i].copy()
            dst = distance.euclidean(individual, c)
            if dst == 0:
                aux = 1

        return aux

    def getPopInicial(self, df, features_range):
        # The reference individual will always be in the 0 position of the df - so that it is normalized as well (it will be used later in the distance function)
        df.loc[0] = self.original_ind.copy()

        # Counting numbers of repeated individuals
        number_repetitions = 0

        # One more position is used because the zero position was reserved for the reference individual
        while len(df) < self.pop_size + 1:
            # Draw a feature to change
            index_a = rnd.randint(0, self.input_dataset.columns.size - 1)
            while df.columns[index_a] in self.static_list:
                index_a = rnd.randint(0, self.input_dataset.columns.size - 1)

            if not features_range[index_a].unique_value():
                # Mutation
                mutant = self.original_ind.copy()

                new_value = self.getMutationValue(
                    mutant.iloc[index_a], index_a, features_range[index_a]
                )
                mutant.iloc[index_a] = new_value

                ni = self.equal(mutant, df)
                if ni == 0:
                    df.loc[len(df)] = mutant.copy()
                else:
                    # Assesses whether the GA is producing too many repeated individuals.
                        number_repetitions = number_repetitions + 1
                        if number_repetitions == 2 * self.pop_size:
                            self.pop_size = round(self.pop_size - self.pop_size * 0.1)
                            self.mutation_proba = self.mutation_proba + 0.1
                            number_repetitions = 0

    # Complete the standardized proximity and similarity assessments for each individual
    def getNormalEvaluation(self, evaluation, aval_norma):
        scaler2 = preprocessing.MinMaxScaler()
        aval_norma2 = scaler2.fit_transform(aval_norma)

        i = 0
        while i < len(evaluation):
            evaluation[i].aval_norm = (
                self.L1 * aval_norma2[i, 0]
                + self.L2 * aval_norma2[i, 1]
                + aval_norma2[i, 2]
            )
            evaluation[i].dist_norm = (
                self.L1 * aval_norma2[i, 0] + self.L2 * aval_norma2[i, 1]
            )

            i = i + 1

    def numChanges(self, ind_con):
        num = 0
        for i in range(len(self.original_ind)):
            if self.original_ind[i] != ind_con[i]:
                num = num + 1

        return num

    def fitness(self, population, evaluation, ind_cur_class):
        def getProximityEvaluation(proba):
            # Penalizes the individual who is in the negative class
            if proba < 0.5:
                predict_score = 0
            else:
                predict_score = proba

            return predict_score

        # Calculates similarity to the original instance
        def getEvaluationDist(ind, X_train_minmax):
            # Normalizes the data so that the different scales do not bias the distance
            a = X_train_minmax[0]
            b = X_train_minmax[ind]
            dst = distance.euclidean(a, b)

            return dst

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            predict_proba = self.model.predict_proba(population)

        # Calculating the distance between instances
        scaler = preprocessing.MinMaxScaler()
        X_train_minmax = scaler.fit_transform(population)

        i = 0
        aval_norma = []
        while i < len(population):
            proximityEvaluation = getProximityEvaluation(
                predict_proba[i, ind_cur_class]
            )
            evaldist = getEvaluationDist(i, X_train_minmax)
            # The original individual is in the 1st position
            numChanges = self.numChanges(population.loc[i])

            ind = individual(
                i,
                proximityEvaluation,
                evaldist,
                numChanges,
                0,
                0,
                predict_proba[i, ind_cur_class],
            )
            aval_norma.append([evaldist, numChanges, proximityEvaluation])
            evaluation.append(ind)
            i = i + 1

        self.getNormalEvaluation(evaluation, aval_norma)

    # Given a counterfactual solution returns the list of modified columns
    def getColumns(self, counter_solution):
        colums = []
        for j in range(0, len(counter_solution)):
            colums.append(counter_solution[j].column)

        return colums

    # Checks if the new solution is contained in the solutions already found
    def contained_solution(
        self,
        original_instance,
        current_list,
        current_column_list,
        new_solution,
        new_column_solution,
    ):
        contained = False
        for i in range(0, len(current_list)):
            if set(current_column_list[i]).issubset(new_column_solution):
                for j in range(0, len(current_list[i])):
                    pos = new_column_solution.index(current_list[i][j].column)
                    distancia_a = abs(
                        original_instance[current_list[i][j].column]
                        - current_list[i][j].value
                    )
                    distancia_b = abs(
                        original_instance[current_list[i][j].column]
                        - new_solution[pos].value
                    )
                    if distancia_b >= distancia_a:
                        contained = True

        return contained

    def elitism(self, evaluation, df, parents):

        num_elit = round(self.per_elit * self.pop_size)

        aval = []
        aval = evaluation.copy()
        aval.sort(key=lambda individual: individual.aval_norm)

        # contrafactual_ind = pd.DataFrame(columns=self.input_dataset.columns)
        solution_list = []
        solution_colums_list = []

        i = 0
        numContraf = 0
        while i < len(aval) and numContraf <= num_elit + 1:
            # Checks if the example belongs to the counterfactual class
            if aval[i].predict_proba < 0.5:
                ind_changes = []
                ind_colums_change = []

                # Gets counterfactual example change list
                ind_changes = self.getChanges(aval[i].index, parents)
                # Generates the list of columns modified in the counterfactual to check if there is already a solution with that set of columns
                ind_colums_change = self.getColumns(ind_changes)

                if ind_colums_change not in solution_colums_list:
                    # Check if one solution is a subset of the other
                    if not self.contained_solution(
                        self.original_ind,
                        solution_list,
                        solution_colums_list,
                        ind_changes,
                        ind_colums_change,
                    ):
                        # Include counterfactual in the list of examples of the final solution
                        df.loc[len(df)] = parents.iloc[aval[i].index].copy()

                        # Add to the list of solutions (changes only)
                        solution_list.append(ind_changes)
                        # Used to compare with the next counterfactuals (to ensure diversity)
                        solution_colums_list.append(ind_colums_change)

                        numContraf = numContraf + 1

            i = i + 1
        return solution_list

    def roulette_wheel(self, evaluation):
        summation = 0
        # Performs roulette wheel to select parents who will undergo genetic operations
        for i in range(1, len(evaluation)):
            summation = summation + 1 / evaluation[i].aval_norm

        roulette = rnd.uniform(0, summation)

        roulette_score = 1 / evaluation[1].aval_norm
        i = 1
        while roulette_score < roulette:
            i += 1
            roulette_score += 1 / evaluation[i].aval_norm

        return i

    def crossover(self, df, parents, evaluation, number_cross_repetitions):
        child = []

        corte = rnd.randint(0, self.input_dataset.columns.size - 1)

        index1 = self.roulette_wheel(evaluation)
        index2 = self.roulette_wheel(evaluation)

        ind_a = parents.iloc[index1].copy()
        ind_b = parents.iloc[index2].copy()

        crossover_op = rnd.random()
        if crossover_op <= self.cros_proba:
            child[:corte] = ind_a[:corte].copy()
            child[corte:] = ind_b[corte:].copy()
        else:
            child = ind_a.copy()

        ni = self.equal(child, df)
        if ni == 0:
            df.loc[len(df)] = child.copy()
        else:
            # Assesses whether the GA is producing too many repeated individuals.
                number_cross_repetitions = number_cross_repetitions + 1
                if number_cross_repetitions == self.pop_size:
                    self.pop_size = round(self.pop_size - self.pop_size * 0.1)
                    self.mutation_proba = self.mutation_proba + 0.1
                    number_cross_repetitions = 0
        return number_cross_repetitions

    def mutation(self, df, individual_pos, features_range):
        ni = 1
        # Does not allow repeated individual
        while ni == 1:
            # Draw a feature to change
            index_a = rnd.randint(0, self.input_dataset.columns.size - 1)
            while df.columns[index_a] in self.static_list:
                index_a = rnd.randint(0, self.input_dataset.columns.size - 1)

            if not features_range[index_a].unique_value():
                # Mutation
                mutant = df.iloc[individual_pos].copy()

                # Draw the value to be changed
                new_value = self.getMutationValue(
                    mutant.iloc[index_a], index_a, features_range[index_a]
                )
                mutant.iloc[index_a] = new_value

                ni = self.equal(mutant, df)
                if ni == 0:
                    df.loc[individual_pos] = mutant.copy()

    def getChanges(self, ind, dfComp):
        changes = []

        for i in range(len(dfComp.iloc[ind])):
            if self.original_ind[i] != dfComp.loc[ind][i]:
                counter_change_ind = counter_change(
                    dfComp.columns[i], dfComp.loc[ind][i]
                )
                changes.append(counter_change_ind)

        return changes

    # Generates the solution from the final population
    def getContrafactual(self, df, aval):

        contrafactual_ind = pd.DataFrame(columns=self.input_dataset.columns)
        solution_list = []
        solution_colums_list = []

        i = 0
        numContraf = 0
        while i < len(aval) and numContraf < self.K:
            # Checks if the example belongs to the counterfactual class
            if aval[i].predict_proba < 0.5:
                ind_changes = []
                ind_colums_change = []

                # Gets counterfactual example change list
                ind_changes = self.getChanges(aval[i].index, df)
                # Generates the list of columns modified in the counterfactual to check if there is already a solution with that set of columns
                ind_colums_change = self.getColumns(ind_changes)

                if ind_colums_change not in solution_colums_list:
                    # Check if one solution is a subset of the other
                    if not self.contained_solution(
                        self.original_ind,
                        solution_list,
                        solution_colums_list,
                        ind_changes,
                        ind_colums_change,
                    ):
                        # Include counterfactual in the list of examples of the final solution
                        contrafactual_ind.loc[len(contrafactual_ind)] = df.iloc[
                            aval[i].index
                        ].copy()

                        # Add to the list of solutions (changes only)
                        solution_list.append(ind_changes)
                        # Used to compare with the next counterfactuals (to ensure diversity)
                        solution_colums_list.append(ind_colums_change)

                        numContraf = numContraf + 1

            i = i + 1

        return contrafactual_ind, solution_list

    def printResults(self, solution):
        print("Result obtained")
        if len(solution) != 0:
            for i in range(0, len(solution)):
                print("\n")
                print(f"{'Counterfactual ' + str(i + 1):^34}")
                for j in range(0, len(solution[i])):
                    print(
                        f"{str(solution[i][j].column):<29} {str(solution[i][j].value):>5}"
                    )
        else:
            print(
                "Solution not found. It may be necessary to adjust the parameters for this instance."
            )

    def explain(self, original_ind, current_class):
        self.original_ind = original_ind  # Original instance
        # self.ind_cur_class = ind_cur_class #Index in the shap corresponds to the original instance class
        self.current_class = current_class  # Original instance class

        ind_cur_class = self.getBadClass()

        # Gets the valid values range of each feature
        features_range = []
        features_range = self.getFeaturesRange()

        # The DataFrame df will have the current population
        df = pd.DataFrame(columns=self.input_dataset.columns)

        # Generates the initial population with popinitial mutants
        self.getPopInicial(df, features_range)
        for g in range(self.num_gen):
            # To use on the parents of each generation
            parents = pd.DataFrame(columns=self.input_dataset.columns)

            # Copy parents to the next generation
            parents = df.copy()
            # df will contain the new population
            df = pd.DataFrame(columns=self.input_dataset.columns)

            evaluation = []

            # Assessing generation counterfactuals
            self.fitness(parents, evaluation, ind_cur_class)
            # The original individual will always be in the 0 position of the df - So that it is normalized too (it will be used later in the distance function)
            df.loc[0] = self.original_ind.copy()

            # Copies to the next generation the per_elit best individuals
            self.elitism(evaluation, df, parents)
            number_cross_repetitions = 0
            while (
                len(df) < self.pop_size + 1
            ):  # +1, as the 1st position is used to store the reference individual
                number_cross_repetitions = self.crossover(
                    df, parents, evaluation, number_cross_repetitions
                )

                mutation_op = rnd.random()
                if mutation_op <= self.mutation_proba:
                    self.mutation(df, len(df) - 1, features_range)

        evaluation = []

        # Evaluating the latest generation
        self.fitness(df, evaluation, ind_cur_class)

        # Order the last generation by distance to the original instance
        evaluation.sort(key=lambda individual: individual.aval_norm)

        # Getting the counterfactual set
        contrafactual_set = pd.DataFrame(columns=self.input_dataset.columns)
        contrafactual_set, solution_list = self.getContrafactual(df, evaluation)

        return contrafactual_set, solution_list


class CCSSE:
    def __init__(
        self,
        dataset_path,
        class_name,
        bb_model,
        samples=None,
        K=5,
        generation=10,
        dataset_size=None,
        *,
        discovery_method: str = "lingam",
        dis_con: list | None = None,
        lim_lambda1: float = 0,
        lim_w_threshold: float = 0.1,
        lim_only_global: bool = False,
    ):
        self.dataset_path = dataset_path
        self.class_name = class_name
        self.samples = samples
        self.K = K
        self.generation = generation
        self.dataset_size = dataset_size
        self.discovery_method = discovery_method.lower()
        self.dis_con = (
            np.array(dis_con, dtype=int).reshape(1, -1) if dis_con is not None else None
        )
        self.lim_lambda1 = lim_lambda1
        self.lim_w_threshold = lim_w_threshold
        self.lim_only_global = lim_only_global

        (
            self.x_train,
            self.x_test,
            self.y_train,
            self.y_test,
            self.dfx_full,
            self.dfy_full,
        ) = self.get_dataset()

        self.bb_model, self.p = self.get_bb_model(bb_model)
        self.explainerCSSE = self.get_model_contrafactual()
        self.model_causal, self.df_causal_effects, self.df_error, self.causal_order = (
            self.get_model_causality()
        )

        self.run_dict = {}

    def _convert_categorical_to_numeric(self, df):
        # Convert categorical to numeric if needed
        df_processed = df.copy()
        for col in df_processed.columns:
            s = df_processed[col]
            if not pd.api.types.is_numeric_dtype(s):
                codes, uniques = pd.factorize(s, sort=False)
                df_processed[col] = codes
        
        return df_processed

    def get_dataset(self):
        df_main = pd.read_csv(self.dataset_path, nrows=self.dataset_size)

        if isinstance(self.class_name, int) or (
            isinstance(self.class_name, str) and self.class_name.isdigit()
        ):
            class_idx = int(self.class_name)
            if df_main.columns.dtype == "object":
                df_main.columns = df_main.columns.astype(str)
            class_name = str(class_idx)
        else:
            class_name = self.class_name

        columns_tmp = [c for c in df_main.columns if c != class_name]
        
        # Store original data types for dis_con inference before conversion
        self._df_main_original = df_main[columns_tmp].copy()

        x_train, x_test, y_train, y_test = train_test_split(
            df_main[columns_tmp], df_main[class_name], test_size=0.1, random_state=42
        )

        # Convert categorical to numeric for training data
        x_train = self._convert_categorical_to_numeric(x_train)
        x_test = self._convert_categorical_to_numeric(x_test)

        dfx_full = pd.concat([x_train, x_test])
        dfy_full = pd.concat([y_train, y_test])

        return x_train, x_test, y_train, y_test, dfx_full, dfy_full

    def get_bb_model(self, bb_model_name):
        if bb_model_name == "rf":
            bb_model = RandomForestClassifier()
            bb_model.fit(self.x_train, self.y_train)

            p = bb_model.predict(self.x_test)

            return bb_model, p
        elif bb_model_name == "rn":
            bb_model = MLPClassifier()
            bb_model.fit(self.x_train, self.y_train)

            p = bb_model.predict(self.x_test)

            return bb_model, p

    def get_model_contrafactual(self):
        return CSSE(self.dfx_full, self.bb_model, K=self.K, num_gen=self.generation)

    def get_model_causality(self):
        X = self.dfx_full.copy()
        
        # Infer dis_con from original types if needed (use original data before conversion)
        if self.discovery_method == "lim" and (self.dis_con is None or self.dis_con.shape[1] != X.shape[1]):
            dis = []
            df_original = getattr(self, '_df_main_original', X)
            for col in X.columns:
                s = df_original[col] if col in df_original.columns else X[col]
                if pd.api.types.is_float_dtype(s):
                    dis.append(1)
                elif pd.api.types.is_integer_dtype(s):
                    nunique = s.nunique(dropna=True)
                    is_cont = 1 if nunique > 10 else 0
                    dis.append(is_cont)
                else:
                    dis.append(0)
            self.dis_con = np.array(dis, dtype=int).reshape(1, -1)
        
        # Convert categorical to numeric if needed (dfx_full should already be converted, but double-check)
        X = self._convert_categorical_to_numeric(X)
        X = X.astype(float)
        
        if self.discovery_method == "lingam":
            model_causal = lingam.DirectLiNGAM()
            model_causal.fit(X)
        elif self.discovery_method == "lim":
            lim = LiM(lambda1=self.lim_lambda1, w_threshold=self.lim_w_threshold)
            lim.fit(
                X.values,
                self.dis_con,
                only_global=self.lim_only_global,
                is_poisson=False,
            )

            class _Wrap:
                pass

            model_causal = _Wrap()
            model_causal.adjacency_matrix_ = lim.adjacency_matrix_

            # Para manter compatibilidade com fluxo existente
            def _fake_causal_order():
                # ordem topológica simples pela soma das arestas de entrada
                W = model_causal.adjacency_matrix_
                order = list(np.argsort(W.sum(axis=0)))
                return order

            model_causal.causal_order_ = _fake_causal_order()
        else:
            raise ValueError("discovery_method deve ser 'lingam' ou 'lim'")

        labels = [f"{i}" for i in self.dfx_full.columns]
        causal_order = [labels[x] for x in model_causal.causal_order_]

        matrix = model_causal.adjacency_matrix_
        from_list = []
        to_list = []
        effect_list = []

        # Iteração sobre a matriz para extrair os valores e suas posições
        for i in range(len(matrix)):
            for j in range(len(matrix[i])):
                if matrix[i][j] != 0:
                    from_list.append(j)
                    to_list.append(i)
                    effect_list.append(matrix[i][j])

        # Criando o DataFrame
        df_causal_effects = pd.DataFrame(
            {"from": from_list, "to": to_list, "effect": effect_list}
        )
        labels = [f"{i}" for i in self.dfx_full.columns]
        df_causal_effects["from"] = df_causal_effects["from"].apply(lambda x: labels[x])
        df_causal_effects["to"] = df_causal_effects["to"].apply(lambda x: labels[x])

        # Se for LiM, não há método de erro; criar df_error vazio compatível
        if self.discovery_method == "lingam":
            matrix_error = model_causal.get_error_independence_p_values(self.dfx_full)
            from_list = []
            to_list = []
            effect_list = []
            for i in range(len(matrix_error)):
                for j in range(i + 1, len(matrix_error[i])):
                    if matrix_error[i][j] != 0:
                        from_list.append(j)
                        to_list.append(i)
                        effect_list.append(matrix_error[i][j])
            df_error = pd.DataFrame(
                {"from": from_list, "to": to_list, "effect": effect_list}
            )
            labels = [f"{i}" for i in self.dfx_full.columns]
            df_error["from"] = df_error["from"].apply(lambda x: labels[x])
            df_error["to"] = df_error["to"].apply(lambda x: labels[x])
            df_error.fillna(0, inplace=True)
        else:
            df_error = pd.DataFrame(columns=["from", "to", "effect"])

        return model_causal, df_causal_effects, df_error, causal_order

    def print_causal_graph(self):
        make_dot(self.model_causal.adjacency_matrix_)

    def run_causal(self):
        self.run_dict = {}
        max_samples = len(self.x_test) if hasattr(self, "x_test") else 10

        if isinstance(self.samples, list):
            for sample in self.samples:
                if sample < max_samples:
                    self.run_causal_sample(sample)
        elif isinstance(self.samples, int):
            actual_samples = min(self.samples, max_samples)
            for sample in range(actual_samples):
                try:
                    self.run_causal_sample(sample)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
        else:
            actual_samples = min(10, max_samples)
            for sample in range(actual_samples):
                try:
                    self.run_causal_sample(sample)
                except Exception as e:
                    import traceback
                    traceback.print_exc()

    def run_causal_sample(self, sample):
        if isinstance(self.samples, list):
            original_instance = self.dfx_full.iloc[sample]
        else:
            if sample >= len(self.x_test):
                return
            original_instance = self.x_test.iloc[sample]
        self.run_dict[sample] = {}
        self.run_dict[sample]["original_instance"] = original_instance

        causal_explain = self.get_causal_explain(sample)
        self.run_dict[sample]["causal_explain"] = causal_explain

    def analyse_contrafac(self, contrafac, df, original_ind):
        columns = [x.column for x in contrafac]
        condicao = (df["to"].isin(columns)) & (df["from"].isin(columns))
        ind = original_ind[columns]
        return [contrafac, df[condicao], ind]

    def get_causal_explain(self, sample):
        if isinstance(self.samples, list):
            original_ind = self.dfx_full.iloc[sample].copy()
        else:
            if sample >= len(self.x_test):
                raise IndexError(
                    f"Sample {sample} está fora do range do x_test (tamanho: {len(self.x_test)})"
                )
            if sample >= len(self.p):
                raise IndexError(
                    f"Sample {sample} está fora do range do p (tamanho: {len(self.p)})"
                )
            original_ind = self.x_test.iloc[sample].copy()
        self.explainerCSSE.current_class = self.p[sample]
        self.explainerCSSE.original_ind = original_ind

        ind_cur_class = self.explainerCSSE.getBadClass()

        # Gets the valid values range of each feature
        features_range = []
        features_range = self.explainerCSSE.getFeaturesRange()

        # The DataFrame df will have the current population
        df = pd.DataFrame(columns=self.explainerCSSE.input_dataset.columns)

        # Generates the initial population with popinitial mutants
        self.explainerCSSE.getPopInicial(df, features_range)
        df_causal = df.copy()
        dict_dfs = {}

        # for g in tqdm(range(self.explainerCSSE.num_gen), desc= "Processing..."):
        for g in range(self.generation):

            # To use on the parents of each generation
            old_parents = pd.DataFrame(columns=self.explainerCSSE.input_dataset.columns)

            # Copy parents to the next generation
            old_parents = df_causal.copy()
            dict_dfs[g] = {}

            parents_causal = self.apply_causality(old_parents)
            dict_dfs[g]["causal_parents"] = parents_causal
            # df will contain the new population
            df_causal = pd.DataFrame(columns=self.explainerCSSE.input_dataset.columns)
            evaluation_causal = []

            # Assessing generation counterfactuals
            self.explainerCSSE.fitness(
                dict_dfs[g]["causal_parents"], evaluation_causal, ind_cur_class
            )

            # The original individual will always be in the 0 position of the df - So that it is normalized too (it will be used later in the distance function)
            df_causal.loc[0] = original_ind.copy()

            # Copies to the next generation the per_elit best individuals
            self.explainerCSSE.elitism(evaluation_causal, df_causal, parents_causal)
            number_cross_repetitions = 0
            while (
                len(df_causal) < self.explainerCSSE.pop_size + 1
            ):  # +1, as the 1st position is used to store the reference individual
                number_cross_repetitions_causal = self.explainerCSSE.crossover(
                    df_causal,
                    parents_causal,
                    evaluation_causal,
                    number_cross_repetitions,
                )

                mutation_op = rnd.random()
                if mutation_op <= self.explainerCSSE.mutation_proba:
                    self.explainerCSSE.mutation(
                        df_causal, len(df_causal) - 1, features_range
                    )

        evaluation = []
        evaluation_causal = []

        # Apply causality to the final generation before evaluation
        df_causal_final = self.apply_causality(df_causal)

        # Evaluating the latest generation
        self.explainerCSSE.fitness(df_causal_final, evaluation_causal, ind_cur_class)

        # Order the last generation by distance to the original instance
        evaluation_causal.sort(key=lambda individual: individual.aval_norm)

        # Getting the counterfactual CAUSAL set
        contrafactual_set_causal, solution_list_causal = (
            self.explainerCSSE.getContrafactual(df_causal_final, evaluation_causal)
        )

        dict_dfs["contrafactual_set_causal"] = contrafactual_set_causal
        dict_dfs["solution_list_causal"] = solution_list_causal

        df_contrafac_causal = self.get_contrafac_df_causal(solution_list_causal)
        return [solution_list_causal, df_contrafac_causal, original_ind]

    def apply_causality(self, df):
        df_apply_causal = pd.DataFrame(columns=df.columns)
        original = df.iloc[0]
        df_apply_causal.loc[0] = original
        for index, df_row in df.iloc[1:].iterrows():
            causal_ind = df_row.copy()
            for column in self.causal_order:
                value_diff = causal_ind[column] - original[column]
                if value_diff != 0:
                    tmp_effects = self.df_causal_effects[
                        self.df_causal_effects["from"] == column
                    ]
                    for idx, row in tmp_effects.iterrows():
                        error_value = 0.0
                        if len(self.df_error) > 0:
                            tmp_error = self.df_error[
                                (self.df_error["from"].isin([column, row["to"]]))
                                | (self.df_error["to"].isin([column, row["to"]]))
                            ]
                            if len(tmp_error) > 0:
                                error_value = tmp_error["effect"].iloc[0]
                        causal_ind[row["to"]] = (
                            causal_ind[row["to"]]
                            + (value_diff * row["effect"])
                            + error_value
                        )
            df_apply_causal.loc[len(df_apply_causal)] = causal_ind
        return df_apply_causal

    def get_contrafac_df_causal(self, solution_list_causal):
        lista_solution_causal = [
            [t.column for t in sublist] for sublist in solution_list_causal
        ]

        # Inicializa uma lista para armazenar os resultados
        resultados = []

        # Loop sobre os valores na lista
        for lista_valores in lista_solution_causal:
            if len(lista_valores) > 1:
                for v1 in lista_valores:
                    for v2 in lista_valores:
                        if v1 != v2:
                            # Cria uma condição para cada par de valores diferentes na lista
                            condicao = (self.df_causal_effects["to"].isin([v1, v2])) & (
                                self.df_causal_effects["from"].isin([v1, v2])
                            )
                            # Realiza a busca no DataFrame usando a condição e armazena os resultados
                            resultados.append(self.df_causal_effects[condicao])

        # Concatena os resultados em um único DataFrame
        if resultados:
            resultado_final = pd.concat(resultados)
            resultado_final = resultado_final.drop_duplicates()
        else:
            resultado_final = pd.DataFrame(columns=self.df_causal_effects.columns)

        return resultado_final

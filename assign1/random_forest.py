from typing import Optional, Sequence, Mapping
import numpy as np
import pandas as pd
import random


class Node(object):
    def __init__(self, node_size: int, node_class: str, depth: int, single_class:bool = False):
        # Every node is a leaf unless you set its 'children'
        self.is_leaf = True
        # Each 'decision node' has a name. It should be the feature name
        self.name = None
        # All children of a 'decision node'. Note that only decision nodes have children
        self.children = {}
        # Whether corresponding feature of this node is numerical or not. Only for decision nodes.
        self.is_numerical = None
        # Threshold value for numerical decision nodes. If the value of a specific data is greater than this threshold,
        # it falls under the 'ge' child. Other than that it goes under 'l'. Please check the implementation of
        # get_child_node for a better understanding.
        self.threshold = None
        # The class of a node. It determines the class of the data in this node. In this assignment it should be set as
        # the mode of the classes of data in this node.
        self.node_class = node_class
        # Number of data samples in this node
        self.size = node_size
        # Depth of a node
        self.depth = depth
        # Boolean variable indicating if all the data of this node belongs to only one class. This is condition that you
        # want to be aware of so you stop expanding the tree.
        self.single_class = single_class

    def set_children(self, children):
        self.is_leaf = False
        self.children = children

    def get_child_node(self, feature_value)-> 'Node':
        if not self.is_numerical:
            return self.children[feature_value]
        else:
            if feature_value >= self.threshold:
                return self.children['ge'] # ge stands for greater equal
            else:
                return self.children['l'] # l stands for less than


class RandomForest(object):
    def __init__(self, n_classifiers: int,
                 criterion: Optional['str'] = 'gini',
                 max_depth: Optional[int] = None,
                 min_samples_split: Optional[int] = None,
                 max_features: Optional[int] = None):
        """
        :param n_classifiers:
            number of trees to generated in the forrest
        :param criterion:
            The function to measure the quality of a split. Supported criteria are “gini” for the Gini
            impurity and “entropy” for the information gain.
        :param max_depth:
            The maximum depth of the trees.
        :param min_samples_split:
            The minimum number of samples required to be at a leaf node
        :param max_features:
            The number of features to consider for each tree.
        """
        self.n_classifiers = n_classifiers
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = np.array([])
        self.criterion_func = self.entropy if criterion == 'entropy' else self.gini


    def fit(self, X: pd.DataFrame, y_col: str)->float:
        """
        :param X: data
        :param y_col: label column in X
        :return: accuracy of training dataset
        """
        features = self.process_features(X, y_col)
        for i in range(self.n_classifiers):
            print("generating tree ", i)
            sampled_dataset= X.sample(n=len(X), replace=True)
            self.trees=np.append(self.trees,self.generate_tree(sampled_dataset,y_col,features))
        print("trees generated")
        return self.evaluate(X, y_col)

    def predict(self, X: pd.DataFrame)->np.ndarray:
        """
        :param X: data
        :return: aggregated predictions of all trees on X. Use voting mechanism for aggregation.
        """

        predictions = np.array([])
        for _,xi in X.iterrows():
            predictions_i = np.array([])
            for i in range(self.n_classifiers):
                node_to_expand = self.trees[i]
                while node_to_expand.is_leaf != True:
                    evaluated_feature = node_to_expand.name
                    if(type(xi[evaluated_feature])==str and not(xi[evaluated_feature] in node_to_expand.children.keys())):
                        break
                    else:
                        node_to_expand=node_to_expand.get_child_node(xi[evaluated_feature])
                predictions_i=np.append(predictions_i,node_to_expand.node_class)
            vals, counts = np.unique(predictions_i, return_counts=True)
            mode_value = np.where(counts == np.max(counts))[0][0]
            predictions=np.append(predictions,predictions_i[mode_value])
        return predictions

    def evaluate(self, X: pd.DataFrame, y_col: str)-> int:
        """
        :param X: data
        :param y_col: label column in X
        :return: accuracy of predictions on X
        """
        preds = self.predict(X)
        acc = sum(preds == X[y_col]) / len(preds)
        return acc

    def generate_tree(self, X: pd.DataFrame, y_col: str,   features: Sequence[Mapping])->Node:
        """
        Method to generate a decision tree. This method uses self.split_tree() method to split a node.
        :param X:
        :param y_col:
        :param features:
        :return: root of the tree
        """
        root = Node(X.shape[0], X[y_col].mode(), 0)
        root.is_leaf=False
        self.split_node(root,X,y_col,features)
        return root

    def split_node(self, node: Node, X: pd.DataFrame, y_col: str, features: Sequence[Mapping]) -> None:
        """
        This is probably the most important function you will implement. This function takes a node, uses criterion to
        find the best feature to slit it, and splits it into child nodes. I recommend to use revursive programming to
        implement this function but you are of course free to take any programming approach you want to implement it.
        :param node:
        :param X:
        :param y_col:
        :param features:
        :return:
        """
        if (node.single_class == True) or (node.size < self.min_samples_split) or (self.max_depth == node.depth):
            node.node_class=X[y_col].mode()
            node.is_leaf=True
            return
        else:
            features_arr = np.array([])
            rand_features = random.sample(features, self.max_features)
            if self.criterion == 'gini':
            # pick the feature to split based on minimum index
                for f in rand_features:
                    features_arr = np.append(features_arr, self.gini(X, f, y_col))
                min = np.min(features_arr)
                idx = np.where(features_arr == min)[0][0]
            else:
                # use maximum information gain from entropy
                for f in rand_features:
                    features_arr = np.append(features_arr, self.entropy(X, f, y_col))
                max = np.max(features_arr)
                idx = np.where(features_arr == max)[0][0]
            node.name = rand_features[idx]['name']
            node.size=X.shape[0]

            if (X[y_col].nunique() == 1):
                node.single_class = True
            else:
                node.single_class = False
            p = 0
            child_labels=[]
            if (rand_features[idx]['dtype'] == 'int64'):
                p = 2
                child_labels=['ge','l']
                node.is_numerical=True
                node.threshold=X[rand_features[idx]['name']].median()
            else:
                child_labels = pd.unique(X[rand_features[idx]['name']])
                p=len(child_labels)
                node.is_numerical=False
                node.threshold=None
            child_nodes={}
            child_node=node
            for label in child_labels:
                if(node.is_numerical):
                    if(label=='ge'):
                        temp = X[X[rand_features[idx]['name']] >= node.threshold]
                        child_node = Node(temp.shape[0], temp[y_col].mode(), node.depth + 1)
                        self.split_node(child_node, temp, y_col, features)
                        child_nodes['ge']=child_node
                    else:
                        temp = X[X[rand_features[idx]['name']] < node.threshold]
                        child_node = Node(temp.shape[0], temp[y_col].mode(), node.depth + 1)
                        self.split_node(child_node, temp, y_col, features)
                        child_nodes['l']=child_node
                else:
                    temp = X[(X[rand_features[idx]['name']] == label)]
                    child_node = Node(temp.shape[0], temp[y_col].mode(), node.depth + 1)
                    self.split_node(child_node, temp, y_col, features)
                    child_nodes[label]=child_node
            node.set_children(child_nodes)


    pass

    def gini(self, X: pd.DataFrame, feature: Mapping, y_col: str) -> float:
        """
        Returns gini index of the give feature
        :param X: data
        :param feature: the feature you want to use to get compute gini score
        :param y_col: name of the label column in X
        :return:
        """

        if feature['dtype'] == 'O':
            vals = X[feature['name']]
            groups = pd.unique(vals)
            sumginis = 0
            greater = X[X[y_col] == '>50K'].count().iloc[0]
            less = X[X[y_col] == '<=50K'].count().iloc[0]
            tree_total = greater + less
            for cat in groups:
                incat = X[(X[feature['name']] == cat)].count().iloc[0]
                class_greater = X[(X[feature['name']] == cat) & (X[y_col] == '>50K')].count().iloc[0]
                class_less = X[(X[feature['name']] == cat) & (X[y_col] == '<=50K')].count().iloc[0]
                p_yes = (class_greater / incat) ** 2
                p_no = (class_less / incat) ** 2
                temp = 1 - p_yes - p_no
                if (incat == 0):
                    sumginis += 0
                else:
                    sumginis += temp * (incat / tree_total)
            return sumginis
        elif feature['dtype'] == 'int64':
            thresh = X[feature['name']].median()
            sumginis = 0
            greater = X[X[y_col] == '>50K'].count().iloc[0]
            less = X[X[y_col] == '<=50K'].count().iloc[0]
            tree_total = greater + less
            # category 1: greater or equal than mode ie high
            cathigh = X[(X[feature['name']] >= thresh)].count().iloc[0]
            class_greater_high = X[(X[feature['name']] >= thresh) & (X[y_col] == '>50K')].count().iloc[0]
            class_less_high = X[(X[feature['name']] >= thresh) & (X[y_col] == '<=50K')].count().iloc[0]
            p_yes = (class_greater_high / cathigh) ** 2
            p_no = (class_less_high / cathigh) ** 2
            temp = 1 - p_yes - p_no
            if (cathigh == 0):
                sumginis += 0
            else:
                sumginis += temp * (cathigh / tree_total)

            # category 2: less than mode ie low
            catlow = X[(X[feature['name']] < thresh)].count().iloc[0]
            class_greater_low = X[(X[feature['name']] < thresh) & (X[y_col] == '>50K')].count().iloc[0]
            class_less_low = X[(X[feature['name']] < thresh) & (X[y_col] == '<=50K')].count().iloc[0]
            p_yes2 = (class_greater_low / catlow) ** 2
            p_no2 = (class_less_low / catlow) ** 2
            temp2 = 1 - p_yes2 - p_no2
            if catlow == 0:
                sumginis += 0
            else:
                sumginis += temp2 * (catlow / tree_total)
            return sumginis
        pass

    def entropy(self, X: pd.DataFrame, feature: Mapping, y_col: str) -> float:
        """
        Returns gini index of the give feature
        :param X: data
        :param feature: the feature you want to use to get compute gini score
        :param y_col: name of the label column in X
        :return:
        """
        if feature['dtype'] == 'int64':
            threshold = X[feature['name']].median()
            greater = X[X[y_col] == '>50K'].count().iloc[0]
            less = X[X[y_col] == '<=50K'].count().iloc[0]
            sum = greater + less
            plogpyesT = (greater / sum) * np.log2((greater / sum))
            plogpnoT = (less / sum) * np.log2((less / sum))
            if(greater==0):
                entropy_T=-1*plogpnoT
            elif(less==0):
                entropy_T=-1*plogpyesT
            else:
                entropy_T = -1 * (plogpyesT + plogpnoT)
            sumGain = entropy_T

            # category 1: greater or equal than the threshold, ie mode

            cathigh = X[(X[feature['name']] >= threshold)].count().iloc[0]
            class_greater_high = X[(X[feature['name']] >= threshold) & (X[y_col] == '>50K')].count().iloc[0]
            class_less_high = X[(X[feature['name']] >= threshold) & (X[y_col] == '<=50K')].count().iloc[0]
            plogp1 = (class_greater_high / cathigh) * np.log2((class_greater_high / cathigh))
            plogp2 = (class_less_high / cathigh) * np.log2((class_less_high / cathigh))
            if class_greater_high == 0:
                ent = -1 * plogp2
            elif class_less_high == 0:
                ent = -1 * plogp1
            else:
                ent = -1 * (plogp1 + plogp2)
            if cathigh == 0:
                sumGain = sumGain - 0
            else:
                sumGain = sumGain - ((cathigh / sum) * ent)

            # category 2: less than the threshold, ie the mode
            catlow = X[(X[feature['name']] < threshold)].count().iloc[0]
            class_greater_low = X[(X[feature['name']] < threshold) & (X[y_col] == '>50K')].count().iloc[0]
            class_less_low = X[(X[feature['name']] < threshold) & (X[y_col] == '<=50K')].count().iloc[0]
            plogp3 = (class_greater_low / catlow) * np.log2((class_greater_low / catlow))
            plogp4 = (class_less_low / catlow) * np.log2((class_less_low / catlow))
            if class_greater_low == 0:
                ent2 = -1 * plogp4
            elif class_less_low == 0:
                ent2 = -1 * plogp3
            else:
                ent2 = -1 * (plogp3 + plogp4)
            if catlow == 0:
                sumGain = sumGain - 0
            else:
                sumGain = sumGain - ((catlow / sum) * ent2)
            return sumGain
        elif feature['dtype'] == 'O':
            vals = X[feature['name']]
            groups = pd.unique(vals)
            sumGain = 0
            greater = X[X[y_col] == '>50K'].count().iloc[0]
            less = X[X[y_col] == '<=50K'].count().iloc[0]
            sum = greater + less
            plogpyes_tree = (greater / sum) * np.log2((greater / sum))
            plogpno_tree = (less / sum) * np.log2((less / sum))
            if (greater == 0):
                ent_T = -1 * plogpno_tree
            elif (less == 0):
                ent_T = -1 * plogpyes_tree
            else:
                ent_T = -1 * (plogpno_tree + plogpyes_tree)
            sumGain += ent_T
            for cat in groups:
                incat = X[(X[feature['name']] == cat)].count().iloc[0]

                class_greater = X[(X[feature['name']] == cat) & (X[y_col] == '>50K')].count().iloc[0]
                class_less = X[(X[feature['name']] == cat) & (X[y_col] == '<=50K')].count().iloc[0]
                plogp_yes = (class_greater / incat) * np.log2((class_greater / incat))
                plogp_no = (class_less / incat) * np.log2((class_less / incat))
                if class_greater == 0:
                    ent = -1 * plogp_no
                elif class_less == 0:
                    ent = -1 * plogp_yes
                else:
                    ent = -1 * (plogp_no + plogp_yes)
                if (incat == 0):
                    print("subtract 0 because incat is 0")
                    sumGain = sumGain - 0
                else:
                    sumGain = sumGain - (ent * (incat / sum))
            return sumGain
        pass


    def process_features(self, X: pd.DataFrame, y_col: str)->Sequence[Mapping]:
        """
        :param X: data
        :param y_col: name of the label column in X
        :return:
        """
        features = []
        for n,t in X.dtypes.items():
            if n == y_col:
                continue
            f = {'name': n, 'dtype': t}
            features.append(f)
        return features




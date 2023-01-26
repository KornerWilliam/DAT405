from sklearn.datasets import load_iris
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import seaborn as sns
from sklearn import metrics

def create_df():
    iris = load_iris(return_X_y=False,as_frame=True)
    iris = pd.DataFrame(
        data= np.c_[iris['data'], iris['target']],
        columns= iris['feature_names'] + ['target'])
    species = []

    for i in range(len(iris['target'])):
        if iris['target'][i] == 0:
            species.append("setosa")
        elif iris['target'][i] == 1:
            species.append('versicolor')
        else:
            species.append('virginica')

    iris['species'] = species
    iris.drop(columns=['target'],inplace=True)

    # print(iris.head(10))
    # print(iris.describe())

    setosa = iris[iris.species == "setosa"]
    versicolor = iris[iris.species=='versicolor']
    virginica = iris[iris.species=='virginica']



    plt.scatter(setosa['petal length (cm)'], setosa['petal width (cm)'], label="Setosa", facecolor="blue")
    plt.scatter(versicolor['petal length (cm)'], versicolor['petal width (cm)'], label="Versicolor", facecolor="green")
    plt.scatter(virginica['petal length (cm)'], virginica['petal width (cm)'], label="Virginica", facecolor="red")

    plt.xlabel('petal length (cm)')
    plt.ylabel('petal width (cm)')

    plt.grid()
    plt.legend()

    plt.plot(8, 3) # adjusting the length and width of plot

    plt.show()
    return iris

def create_test_sets(iris, test_size = 0.25):
    data_list = np.zeros(shape=(150, 4))
    for i in range(len(iris['species'])):
        data_list[i] = [iris['sepal length (cm)'][i], iris['sepal width (cm)'][i], iris['petal length (cm)'][i],
                        iris['petal width (cm)'][i]]
    x_train, x_test, y_train, y_test = train_test_split(data_list, iris.species, test_size=test_size, random_state=0)
    return x_train, x_test, y_train, y_test

def logistic_regression(x_train, x_test, y_train, y_test):
    #print("Image Data Shape", iris._data.shape)
    #print("Label Data Shape", iris.target.shape)
    logisticRegr = LogisticRegression(multi_class='ovr')
    logisticRegr.fit(x_train, y_train)
    predictions = logisticRegr.predict(x_test)
    score = logisticRegr.score(x_test, y_test)
    cm = metrics.confusion_matrix(y_test, predictions)
    plt.figure(figsize=(9, 9))
    sns.heatmap(cm, annot=True, fmt=".3f", linewidths=.5, square=True, cmap='Blues_r')
    plt.ylabel('Actual label')
    plt.xlabel('Predicted label')
    all_sample_title = 'Accuracy Score: {0}'.format(score)
    plt.title(all_sample_title, size=15)
    plt.show()

def k_nearest(iris):

    pass

if __name__ == "__main__":
    iris = create_df()
    x_train, x_test, y_train, y_test = create_test_sets(iris)
    logistic_regression(x_train, x_test, y_train, y_test)
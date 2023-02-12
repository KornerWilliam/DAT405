import os
import codecs
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
import matplotlib.pyplot as plt
import seaborn as sns

# Specifying references
eham_ref = "/Users/williamkorner/Desktop/Chalmers/DAT405/Assignment 4/easy_ham"
spam_ref = "/Users/williamkorner/Desktop/Chalmers/DAT405/Assignment 4/spam"
hham_ref = '/Users/williamkorner/Desktop/Chalmers/DAT405/Assignment 4/hard_ham'

def load_emails(directory, label):
    emails = []
    email_labels = []

    for item in os.listdir(directory):
        with codecs.open(f"{directory}/{item}", 'r', encoding='utf-8', errors='ignore') as fdata:
            emails.append(fdata.read())
            email_labels.append(label)

    return emails, email_labels

# Building datasets
ham, ham_label = load_emails(eham_ref, 'Ham')
spam, spam_label = load_emails(spam_ref, 'Spam')
hard_ham, hard_ham_label = load_emails(hham_ref,'Hard-Ham')


# Splitting the datasets into train sets and test sets
hamtrain, hamtest, ham_label_train, ham_label_test = train_test_split(ham, ham_label, test_size=0.3, random_state=1)
spamtrain, spamtest, spam_label_train, spam_label_test = train_test_split(spam, spam_label, test_size=0.3, random_state=1)
hard_ham_train, hard_ham_test, hard_ham_label_train, hard_ham_label_test = train_test_split(hard_ham, hard_ham_label, test_size=0.3, random_state=1)


# Combining train sets and test sets into bigger sets
trainset = hamtrain + spamtrain
trainlabels = ham_label_train + spam_label_train
testset = hamtest + spamtest
testlabels = ham_label_test + spam_label_test

trainset_hard_ham = hard_ham_train + spamtrain
trainlabels_hard_ham = hard_ham_label_train + spam_label_train
testset_hard_ham = hard_ham_test + spamtest
testlabels_hard_ham = hard_ham_label_test + spam_label_test


# Initiating vectorizer and NB's
cv = CountVectorizer()
cv_hh = CountVectorizer()
mnb = MultinomialNB()
mnb_hh = MultinomialNB()
bnb = BernoulliNB()
bnb_hh = BernoulliNB()


# Vectorizing the training and test sets
vectorized_trainset = cv.fit_transform(trainset)
vectorized_testset = cv.transform(testset)

hh_vectorized_trainset = cv_hh.fit_transform(trainset_hard_ham)
hh_vectorized_testset = cv_hh.transform(testset_hard_ham)

# Predicting the response for test dataset
mnb.fit(vectorized_trainset, trainlabels)
bnb.fit(vectorized_trainset, trainlabels)

mnb_hh.fit(hh_vectorized_trainset, trainlabels_hard_ham)
bnb_hh.fit(hh_vectorized_trainset, trainlabels_hard_ham)


# Fitting models
pred_mnb = mnb.predict(vectorized_testset)
pred_bnb = bnb.predict(vectorized_testset)

hh_pred_mnb = mnb_hh.predict(hh_vectorized_testset)
hh_pred_bnb = bnb_hh.predict(hh_vectorized_testset)



def create_heatmap(testlabels, pred, classifier,lab1,lab2):
    cm = confusion_matrix(testlabels, pred, labels=[lab1, lab2])
    TP = cm[0][0]
    FP = cm[0][1]
    FN = cm[1][0]
    TN = cm[1][1]

    accuracy = (TP+TN)/(TP+FP+FN+TN)
    TP_rate = TP/(TP+FN)
    FN_rate = FN/(TP+FN)

    plt.figure(figsize=(5, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, xticklabels=[lab1, lab2], yticklabels=[lab1, lab2])
    plt.annotate('TP', xy=(0.5, 0.4), xycoords='data', ha='center', fontsize=20, color='black')
    plt.annotate('TN', xy=(1.5, 1.4), xycoords='data', ha='center', fontsize=20, color='black')
    plt.annotate('FN', xy=(0.5, 1.4), xycoords='data', ha='center', fontsize=20, color='black')
    plt.annotate('FP', xy=(1.5, 0.4), xycoords='data', ha='center', fontsize=20, color='black')
    plt.title(f'{classifier}\nAccuracy = {accuracy}\nTrue Positive Rate = {TP_rate}\nFalse Negative Rate = {FN_rate}',fontsize=7)
    plt.xlabel('True label')
    plt.ylabel('Predicted label')
    plt.show()

create_heatmap(testlabels,pred_mnb, 'Multinomial Naive Bayes','Ham','Spam')
create_heatmap(testlabels,pred_bnb,'Bernoulli Naive Bayes','Ham','Spam')

create_heatmap(testlabels_hard_ham,hh_pred_mnb,'Multinomial Naive Bayes','Hard-Ham','Spam')
create_heatmap(testlabels_hard_ham,hh_pred_bnb,'Bernoulli Naive Bayes','Hard-Ham','Spam')



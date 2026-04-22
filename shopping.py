import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.preprocessing import StandardScaler 
from imblearn.over_sampling import RandomOverSampler 
from sklearn.metrics import classification_report
from sklearn.naive_bayes import GaussianNB
cols=["Administrative","Administrative_Duration","Informational","Informational_Duration","ProductRelated","ProductRelated_Duration","BounceRates","ExitRates","PageValues","SpecialDay","Month","OperatingSystems","Browser","Region","TrafficType","VisitorType","Weekend","Revenue"]
df=pd.read_csv("online_shoppers_intention.csv",names=cols, skiprows=1)
df["Revenue"]=df["Revenue"].astype(int)# to convert true into 1 
df["Weekend"]=df["Weekend"].astype(int)
df=pd.get_dummies(df,columns=["Month","OperatingSystems","Browser","Region","TrafficType","VisitorType"])
shuffled = df.sample(frac=1)
train = shuffled.iloc[:int(0.7*len(df))] # converting the arrays into data frame 
validate = shuffled.iloc[int(0.7*len(df)):int(0.8*len(df))]
test = shuffled.iloc[int(0.8*len(df)):]
def scaling (dataframe, oversample=False):
    x=dataframe.drop("Revenue",axis=1).values
    y=dataframe["Revenue"].values
    if len(x.shape)==1:
        x=x.reshape(-1,1)
    y=y.reshape(-1,)
    if oversample:
       ros=RandomOverSampler()
       x,y=ros.fit_resample(x,y)
    scaler=StandardScaler()
    x=scaler.fit_transform(x)
    return scaler,x,y
def scaling_test(dataframe,scaler):
    x=dataframe.drop("Revenue",axis=1).values
    y=dataframe["Revenue"].values
    if len(x.shape)==1:
     x=x.reshape(-1,1)
    y=y.reshape(-1,)
    x=scaler.transform(x)
    return x,y,scaler
scaler,x_train,y_train=scaling(train,oversample=True)
x_valid,y_valid,_=scaling_test(validate,scaler)
x_test,y_test,_=scaling_test(test,scaler)
# for k nearest neibhour
kNN=KNeighborsClassifier(n_neighbors=5)
kNN.fit(x_train,y_train)
y_pred_k = kNN.predict(x_test)
print("\n =====K NEAREST NEIBHOUR=====")
print(classification_report(y_test,y_pred_k))
# for bayes
nb=GaussianNB()
nb= nb.fit(x_train,y_train)
y_pred_b=nb.predict(x_test)
print("\n =====BAYES=====")
print(classification_report(y_test,y_pred_b))
# for logestic regression
from sklearn.linear_model import LogisticRegression
lr=LogisticRegression()
lr=lr.fit(x_train,y_train)
y_pred_l=lr.predict(x_test)
print("\n =====LOGISTIC REGRESSION=====")
print(classification_report(y_test,y_pred_l))
# for SVM
from sklearn.svm import SVC
slr=SVC()
slr=slr.fit(x_train,y_train)
y_pred_sl=slr.predict(x_test)
print("\n =====SVM=====")
print(classification_report(y_test,y_pred_sl))
# neural network
import tensorflow as tf
def plot_loss(history):
    plt.plot(history.history['loss'] , label='loss')
    plt.plot(history.history['val_loss'], label='val loss')
    plt.xlabel('Epoch')
    plt.ylabel('loss')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_accuracy(history):
    plt.plot(history.history['accuracy'],label="accuracy")
    plt.plot(history.history['val_accuracy'],label="val_accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("accuracy")
    plt.legend()
    plt.grid(True)
    plt.show()

NN=tf.keras.Sequential([tf.keras.layers.Dense(64,activation="relu",input_shape=(x_train.shape[1],)),
                                            tf.keras.layers.Dense(32,activation="relu"),
                                            tf.keras.layers.Dense(16,activation="relu"),
                                            tf.keras.layers.Dense(1,activation="sigmoid")
                                            ])
NN.compile(optimizer=tf.keras.optimizers.Adam(0.001),loss='binary_crossentropy',metrics=["accuracy"])
history=NN.fit(x_train,y_train,epochs=150,batch_size=256,validation_split=0.2,verbose=0)
acc=plot_accuracy(history)# the graph is to check and predict the best values of batch size and epoch as we see here the val accuracy is same as our training data acuraccy
loss=plot_loss(history)# we see our loss is almost same as the loss of the training dataset
y_pred_n=NN.predict(x_test)
y_pred_n=(y_pred_n>0.4).astype(int).reshape(-1,)
print("\n =====NEURAL NETWORK=====")
print(classification_report(y_test,y_pred_n))
print ("\n=========================final best model=========================\n")
from sklearn.metrics import accuracy_score, precision_score, f1_score
result={'KNN':y_pred_k, 'Naive Bayes':y_pred_b, 'Logistic Regression':y_pred_l, 'SVM':y_pred_sl, 'Neural Network':y_pred_n}
comparison=[]
for name,pred in result.items():
   comparison.append({'Model':name,
                      'Accuracy':accuracy_score(y_test,pred), 
                      'Precision':precision_score(y_test,pred),
                     'f1 score':f1_score(y_test,pred) })
comparison_df=pd.DataFrame(comparison)
print(comparison_df.to_string(index=False))
# plotting ROC curve for best performing models 
from sklearn.metrics import roc_curve , auc
model_roc={'logestic regression': lr.predict_proba(x_test)[:,1], 'Neural Network':NN.predict(x_test).flatten()}
for name, prob in model_roc.items():
   FPR, TPR,_=roc_curve(y_test,prob)
   roc_auc=auc(FPR,TPR)
   plt.plot(FPR,TPR,label=f'{name}')
   plt.xlabel("False Positive Rate")
   plt.ylabel("True Positive Rate")
   plt.title('ROC curve')
   plt.grid(True)
   plt.show()
gap=history.history['accuracy'][-1]-history.history['val_accuracy'][-1]
if gap<0.03:
   print("\n ===================The model is performing perfectly without Overfitting=================== \n")
elif gap<0.05:
   print("\n ===================the model is performing well with some minor errors=================== \n")
else:
   print("\n ===================the model is not performing well it's Overfitting=================== \n")
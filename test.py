from keras.models import load_model
import numpy as np
import cv2
from sklearn.metrics import accuracy_score,confusion_matrix
import matplotlib.pyplot as plt


testdata = np.load('testimg.npy')
testlabel = np.load('testimglabel.npy')

# load the trained convolutional neural network and the label
# binarizer
print("[INFO] loading network...")
model = load_model('pokedex.model')
#lb = pickle.loads(open('lb.pickle', "rb").read())

# classify the input image
print("[INFO] classifying image...")
proba = model.predict(testdata)

np.save('testproba.npy',proba)

label = np.load('testimglabel.npy')

result = {'150nm':0, '200nm':0, '300nm':0, '400nm':0, '600nm':0 }
pre = []
true = []
for i in range(proba.shape[0]):
    c = np.argmax(proba[i,:])
    b = np.argmax(label[i,:])
    pre.append(c)
    true.append(b)
    if c ==0:
        result['150nm'] += 1
    elif c ==1:
        result['200nm'] += 1
    elif c ==2:
        result['300nm'] += 1
    elif c ==3:
        result['400nm'] += 1
    else :
        result['600nm'] += 1
print(result)
#print(pre)
    
'''
k = proba.shape
pre = []
true = []
for i in range(k[0]):
    c = np.argmax(proba[i,:])
    b = np.argmax(label[i,:])
    pre.append(c)
    true.append(b)


C = confusion_matrix(pre,true)

title= 'Confusion matrix'
label_name = [ '150nm','200nm','300nm','400nm','600nm']


plt.matshow(C, cmap=plt.cm.YlGnBu)
plt.title(title)
plt.xlabel("True")
plt.ylabel("Prediction")
plt.yticks(range(label_name.__len__()), label_name)
plt.xticks(range(label_name.__len__()), label_name, rotation=45)

#plt.tight_layout()

plt.colorbar()


for i in range(C.shape[0]):
    for j in range(C.shape[0]):
        plt.annotate(C[j, i], xy=(i, j), color = 'r',horizontalalignment='center', verticalalignment='center')


plt.show()

np.save('testpre.npy',pre)
np.save('testtrue.npy',true)
'''

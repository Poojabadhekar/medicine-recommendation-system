#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb
#import warning
#warning.filterwarning('ignore')
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

#Import Model
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier ,GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix


# In[2]:


Medical_System=pd.read_csv("Training.csv.zip")
Medical_System


# In[3]:


Medical_System.shape


# In[4]:


Medical_System.isnull().sum()


# In[5]:


Medical_System.describe()


# In[6]:


Medical_System.head(2)


# In[7]:


Medical_System.prognosis.value_counts()


# In[8]:


Medical_System['prognosis'].unique()


# In[9]:


len(Medical_System['prognosis'].unique())


# In[10]:


x=Medical_System.drop('prognosis',axis=1)
y=Medical_System['prognosis']


# In[11]:


le=LabelEncoder()
le.fit(y)
y=le.transform(y)


# In[12]:


y


# In[13]:


x


# In[14]:


x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,random_state=42)


# In[15]:


x_train


# In[16]:


x_test


# In[17]:


models={
    'SVC':SVC(kernel='linear'),
    'Random_forest':RandomForestClassifier(n_estimators=100,random_state=42),
    'Gradiant_Boosting':GradientBoostingClassifier(n_estimators=100,random_state=42),
    'MultiNomialNB':MultinomialNB(),
    'Kneighburs': KNeighborsClassifier(n_neighbors=5)
}


for model_name,model in models.items():
    model.fit(x_train,y_train)
    
    y_pred=model.predict(x_test)
    
    accuracy=accuracy_score(y_test,y_pred)
    
    cm= confusion_matrix(y_test,y_pred)
    
    print('-==========================================================')
    print(f"{model_name} accuracy:{accuracy}")
    print(f"{model_name} confusion_matrics:{cm}")
    print(np.array2string(cm,separator=","))
    


# In[ ]:


# test


# In[ ]:


import pickle
#svc=SVC()
#svc.fit(x_train,y_train)
#rf=RandomForestClassifier()
#rf.fit(x_train,y_train)


# In[ ]:


pickle.dump(rf,open('rf.pk1','wb'))   #for RF model
pickle.dump(svc,open('svc.pk1','wb'))   #for Svc model


# In[ ]:


rf


# In[ ]:


x_test.iloc[1].values.reshape(1,-1) #test 1


# In[ ]:


rf.predict([[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]]) # test from rf


# In[ ]:


svc.predict([[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]]) # test from rf


# In[ ]:


x_test.iloc[7].values.reshape(1,-1) #test 2


# In[ ]:


rf.predict([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])


# In[ ]:


y_test


# In[24]:


# load few data set

precaution=pd.read_csv("precautions_df.csv")
workout=pd.read_csv("workout_df.csv")
medication=pd.read_csv("medications.csv")
diets=pd.read_csv("diets.csv")
description=pd.read_csv("description.csv")


# In[25]:


precaution


# In[ ]:


def helper(dis):
    
    descr=description[description['Disease']==dis['Description']]
    descr="".join({w for w in descr})
    
    pre=precaution[precaution['Disease']==dis][['Precaution_1','Precaution_2','Precaution_3','Precaution_4']]
    pre=[col for col in pre.values]
    
    die=diets[diets['Disease']==dis]['Diet']
    die=[die for die in die.values]
    
    work=workout[workout['disease']==dis]['workout']
    
    med=medication[medication['Disease']==dis]['Medication']
    med=[med for med in med.values]
    
    return descr, pre , die ,med, work

symptom_dict={'itching':0,'skin_rash':1,'nodal_skin_eruptions':2,'continuous_sneezing':3,'shivering':4,'chills':5,'joint_pain':6,'stomach_pain':7,'acidity':8,'ulcers_on_tongue':9,'muscle_wasting':10,'vomiting':11,'burning_micturition':12,'spotting_ urination':13,'fatigue':14,'weight_gain':15,'anxiety':16,'cold_hands_and_feets':17,'mood_swings':18,'weight_loss':19,'restlessness':20,'lethargy':21,'patches_in_throat':22,'irregular_sugar_level':23,'cough':24,'high_fever':25,'sunken_eyes':,'breathlessness':,'sweating':,'dehydration':,'indigestion':,'headache':,'yellowish_skin':,'dark_urine':,'nausea':,'loss_of_appetite':,'pain_behind_the_eyes':,'back_pain':,'constipation':,'abdominal_pain':,'diarrhoea':,'mild_fever':,'yellow_urine':,'yellowing_of_eyes':,'acute_liver_failure':,'fluid_overload':,'swelling_of_stomach':,'swelled_lymph_nodes':,'malaise':,'blurred_and_distorted_vision':,'phlegm':,'throat_irritation':,'redness_of_eyessinus_pressure':,'runny_nose':,'congestion':,'chest_pain':,'weakness_in_limbs':,'fast_heart_rate':,'pain_during_bowel_movements':,'pain_in_anal_region':,'bloody_stool':,'irritation_in_anus':,'neck_pain':,'dizziness':,'cramps':,'bruising':,'obesitys':,'wollen_legs':,'swollen_blood_vessels':,'puffy_face_and_eyes':,'enlarged_thyroid':,'brittle_nails':,'swollen_extremeties':,'excessive_hunger':,'extra_marital_contacts':,'drying_and_tingling_lips':,'urred_speech':,'knee_pain':,'hip_joint_pain':,'muscle_weakness':,'stiff_neck':,'swelling_joints':,'movement_stiffness':,'spinning_movements':,'loss_of_balance':,'unsteadiness':,'weakness_of_one_body_side':,'loss_of_smell':,	bladder_discomfort	foul_smell_of urine	continuous_feel_of_urine	passage_of_gases	internal_itching	toxic_look_(typhos)	depression	irritability	muscle_pain	altered_sensorium	red_spots_over_body	belly_pain	abnormal_menstruation	dischromic _patches	watering_from_eyes	increased_appetite	polyuria	family_history	mucoid_sputum	rusty_sputum	lack_of_concentration	visual_disturbances	receiving_blood_transfusion	receiving_unsterile_injections	coma	stomach_bleeding	distention_of_abdomen	history_of_alcohol_consumption	fluid_overload	blood_in_sputum	prominent_veins_on_calf	palpitations	painful_walking	pus_filled_pimples	blackheads	scurring	skin_peeling	silver_like_dusting	small_dents_in_nails	inflammatory_nails	blister	red_sore_around_nose	yellow_crust_ooze
'}
disease_list={15:'fungal infection',20:'Hepatitis C',22:'Hepatitis E',3:'Alcoholic hepatitis',36:'Tuberculosis',10:'Common Cold',34:''}


# model prediction
def get_predicted_value(patient_symptoms):
    input_vector=np.zeros(len(symptom_dict))
    for item in paitent_symptoms:
        input_vector[symptom_dict[item]]=1
    return disease_list[svc.predict([input_vector])[0]]


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





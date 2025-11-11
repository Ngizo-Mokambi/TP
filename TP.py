import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

 
titanic = sns.load_dataset('titanic')
 
print(titanic.info())

 
print("Répartition des survivants:\n", titanic['survived'].value_counts())
print("Passagers masculins:\n", titanic[titanic['sex'] == 'male'].head())
print("Âge moyen:", titanic['age'].mean())
print("Âge le plus fréquent:", titanic['age'].mode()[0])
print("Valeurs manquantes:\n", titanic.isnull().sum())

 
titanic['age'].fillna(titanic['age'].mean(), inplace=True)
titanic['embarked'].fillna(titanic['embarked'].mode()[0], inplace=True)
titanic.drop(columns=['deck', 'embark_town', 'alive', 'class', 'who', 'adult_male'], inplace=True)

 
titanic['sex'] = titanic['sex'].map({'male': 0, 'female': 1})

 
plt.figure(figsize=(6, 4))
sns.countplot(x='survived', data=titanic, palette='Set2')
plt.title('Répartition des survivants')
plt.xlabel('Survie (0 = Non, 1 = Oui)')
plt.ylabel('Nombre de passagers')
plt.show()

 
plt.figure(figsize=(8, 5))
sns.histplot(data=titanic, x='age', hue='survived', kde=True, bins=30, palette='husl')
plt.title('Distribution de l\'âge selon la survie')
plt.xlabel('Âge')
plt.ylabel('Nombre de passagers')
plt.show()
 
plt.figure(figsize=(8, 5))
sns.boxplot(x='pclass', y='age', hue='survived', data=titanic, palette='pastel')
plt.title('Âge par classe et survie')
plt.xlabel('Classe')
plt.ylabel('Âge')
plt.show()

 
plt.figure(figsize=(10, 8))
sns.heatmap(titanic.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Matrice de corrélation")
plt.show()

 
plt.figure(figsize=(8, 5))
sns.histplot(titanic['age'], kde=True, color='skyblue')
plt.title("Distribution de l'âge des passagers")
plt.xlabel('Âge')
plt.ylabel('Densité')
plt.show()
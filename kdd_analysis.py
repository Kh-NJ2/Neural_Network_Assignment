import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Perceptron
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score

dataset = pd.read_csv('Sample_KDD.csv')

X = dataset.iloc[:, :-1]  
y = dataset.iloc[:, -1]  

# a) 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y)

print(f"Training dataset - Normal: {y_train.value_counts()['normal']}, Anomaly: {y_train.value_counts()['anomaly']}")
print(f"Testing dataset - Normal: {y_test.value_counts()['normal']}, Anomaly: {y_test.value_counts()['anomaly']}")

# b) 
perceptron = Perceptron()
perceptron.fit(X_train, y_train)

y_pred = perceptron.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Perceptron Classification Accuracy: {accuracy * 100:.2f}%")

# c) 
k_values = [2, 3, 4, 5]
for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42) 
    clusters = kmeans.fit_predict(X)

    print(f"\nK-Means Clustering with k={k}")
    cluster_labels = pd.DataFrame({'Cluster': clusters, 'Class': y})
    
    for cluster in range(k):
        cluster_data = cluster_labels[cluster_labels['Cluster'] == cluster]
        normal_count = cluster_data[cluster_data['Class'] == 'normal'].shape[0]
        anomaly_count = cluster_data[cluster_data['Class'] == 'anomaly'].shape[0]
        total_count = cluster_data.shape[0]

        normal_percentage = (normal_count / total_count) * 100
        anomaly_percentage = (anomaly_count / total_count) * 100
        
        print(f"Cluster {cluster}: Normal: {normal_percentage:.2f}%, Anomaly: {anomaly_percentage:.2f}%")
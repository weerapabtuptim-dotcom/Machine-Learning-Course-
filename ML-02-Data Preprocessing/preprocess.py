from sklearn.preprocessing import StandardScaler
from load_data import load_data             

FEATURES = ["eeg_mean", "eeg_std", "eeg_max", "eeg_min"]
LABEL = "stress"

def preprocess():
    df = load_data()
    X = df[FEATURES]                         
    y = df[LABEL]                            
    print("missing:", X.isna().sum().sum()) 
    scaler = StandardScaler()                
    X_scaled = scaler.fit_transform(X)       
    return X, X_scaled, y                    

if __name__ == "__main__":
    X, X_scaled, y = preprocess()          
    print(X_scaled.shape)
    print(X_scaled.mean(axis=0).round(2))    
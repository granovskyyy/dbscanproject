import unittest
import numpy as np 

from algorithm.dbscan import DBSCAN

class TestDBSCAN(unittest.TestCase):
    def test_single_cluser(self): # Excepted result -all points in one cluster
        X=np.array([[1.0,1.0],[1.1,1.0],[0.9,1.0],[1.1,1.1],[1.0,0.9]])
        model=DBSCAN(eps=0.3, min_samples=3)
        labels = model.fit_predict(X)
        self.assertEqual(len(set(labels)),1)
        self.assertTrue(np.all(labels==0))
        
    def test_two_clusers(self): # Excepted result - two clusters detected 
        X=np.array([[1.0,1.0],[1.1,1.0],[0.9,1.0],[5.0,5.0],[5.1,5.0],[5.0,4.9]])
        model=DBSCAN(eps=0.3, min_samples=2)
        labels = model.fit_predict(X)
        self.assertEqual(len(set(labels)),2)
        
    def test_all_noise(self): #Excepted result - all points classified as noise
        X=np.array([[0.0,0.0],[5.0,5.0],[10.0,10.0]])
        model=DBSCAN(eps=0.1, min_samples=2)
        labels = model.fit_predict(X)
        self.assertTrue(np.all(labels==-1))
    
    def test_noise_points(self): # Excepted result - isolated points classified as noise
        X=np.array([[1.0,1.0],[1.1,1.0],[1.0,1.1],[10.0,10.0]])
        model=DBSCAN(eps=0.3, min_samples=3)
        labels = model.fit_predict(X)
        self.assertEqual(np.sum(labels == -1),1)
        self.assertEqual(labels[3],-1)
        
    def test_border_point(self): # Excepted result - border point in a cluser
        X=np.array([[0.0,0.0],[0.1,0.0],[0.0,0.1],[0.2,0.0],[0.5,0.0],[0.0,0.2]])
        model=DBSCAN(eps=0.3, min_samples=4)
        labels = model.fit_predict(X)
        self.assertEqual(len(set(labels)),1)
        self.assertTrue(np.all(labels==0)) 
    
    def test_fit_return_self(self): # Excepted result - fit() returns the model instance
        X=np.array([[1.0,1.0],[1.1,1.0],[1.0,1.1]])
        model=DBSCAN(eps=0.3, min_samples=2)
        result=model.fit(X)
        self.assertIs(result,model)
        
    def test_fit_predict_matches_labels(self): # Excepted result - fit_predict() should return labels_
        X=np.array([[1.0,1.0],[1.1,1.0],[1.0,1.1]])
        model=DBSCAN(eps=0.3, min_samples=2)
        labels = model.fit_predict(X)
        np.testing.assert_array_equal(labels,model.labels_)
        
if __name__ == "__main__":
    unittest.main()
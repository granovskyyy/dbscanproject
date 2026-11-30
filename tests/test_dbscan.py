import unittest
import numpy as np 

from algorithm.dbscan import DBSCAN

class TestDBSCAN(unittest.TestCase):
    #valid parameters 
    def test_single_cluser(self):  
        """Excepted result -all points in one cluster"""
        X=np.array([[1.0,1.0],[1.1,1.0],[0.9,1.0],[1.1,1.1],[1.0,0.9]])
        model=DBSCAN(eps=0.3, min_samples=3)
        labels = model.fit_predict(X)
        self.assertEqual(len(set(labels)),1)
        self.assertTrue(np.all(labels==0))
        
    def test_two_clusers(self): 
        """Excepted result - two clusters detected"""
        X=np.array([[1.0,1.0],[1.1,1.0],[0.9,1.0],[5.0,5.0],[5.1,5.0],[5.0,4.9]])
        model=DBSCAN(eps=0.3, min_samples=2)
        labels = model.fit_predict(X)
        self.assertEqual(len(set(labels)),2)
        
    def test_all_noise(self): 
        """Excepted result - all points classified as noise"""
        X=np.array([[0.0,0.0],[5.0,5.0],[10.0,10.0]])
        model=DBSCAN(eps=0.1, min_samples=2)
        labels = model.fit_predict(X)
        self.assertTrue(np.all(labels==-1))
    
    def test_noise_points(self): 
        """Excepted result - isolated points classified as noise"""
        X=np.array([[1.0,1.0],[1.1,1.0],[1.0,1.1],[10.0,10.0]])
        model=DBSCAN(eps=0.3, min_samples=3)
        labels = model.fit_predict(X)
        self.assertEqual(np.sum(labels == -1),1)
        self.assertEqual(labels[3],-1)
        
    def test_border_point(self): 
        """Excepted result - border point in a cluser"""
        X=np.array([[0.0,0.0],[0.1,0.0],[0.0,0.1],[0.2,0.0],[0.5,0.0],[0.0,0.2]])
        model=DBSCAN(eps=0.3, min_samples=4)
        labels = model.fit_predict(X)
        self.assertEqual(len(set(labels)),1)
        self.assertTrue(np.all(labels==0)) 
    
    def test_fit_return_self(self): 
        """Excepted result - fit() returns the model instance"""
        X=np.array([[1.0,1.0],[1.1,1.0],[1.0,1.1]])
        model=DBSCAN(eps=0.3, min_samples=2)
        result=model.fit(X)
        self.assertIs(result,model)
        
    def test_fit_predict_matches_labels(self): 
        """Excepted result - fit_predict() should return labels_"""
        X=np.array([[1.0,1.0],[1.1,1.0],[1.0,1.1]])
        model=DBSCAN(eps=0.3, min_samples=2)
        labels = model.fit_predict(X)
        np.testing.assert_array_equal(labels,model.labels_)
    
    
    # invalid parameters

    def test_zero_eps(self):
        """eps cannot be zero."""
        with self.assertRaises(ValueError):
            DBSCAN(eps=0, min_samples=3)

    def test_negative_eps(self):
        """eps cannot be negative."""
        with self.assertRaises(ValueError):
            DBSCAN(eps=-1, min_samples=3)

    def test_infinite_eps(self):
        """eps cannot be infinite."""
        with self.assertRaises(ValueError):
            DBSCAN(eps=float("inf"), min_samples=3)

    def test_zero_min_samples(self):
        """min_samples must be positive."""
        with self.assertRaises(ValueError):
            DBSCAN(eps=0.5, min_samples=0)

    def test_negative_min_samples(self):
        """min_samples cannot be negative."""
        with self.assertRaises(ValueError):
            DBSCAN(eps=0.5, min_samples=-3)

    def test_non_integer_min_samples(self):
        """min_samples must be an integer."""
        with self.assertRaises(ValueError):
            DBSCAN(eps=0.5, min_samples=2.5)

    # INVALID DATASETS

    def test_empty_dataset(self):
        """Empty dataset should raise ValueError."""
        X = np.empty((0, 2))
        model = DBSCAN(eps=0.5, min_samples=3)
        with self.assertRaises(ValueError):
            model.fit(X)

    def test_nan_values(self):
        """Dataset cannot contain NaN values."""

        X = np.array([
            [1.0, 1.0],
            [np.nan, 2.0],
            [3.0, 3.0]
        ])

        model = DBSCAN(eps=0.5, min_samples=2)

        with self.assertRaises(ValueError):
            model.fit(X)

    def test_infinite_values(self):
        """Dataset cannot contain infinite values."""
        X = np.array([[1.0, 1.0],[np.inf, 2.0],[3.0, 3.0]])
        model = DBSCAN(eps=0.5, min_samples=2)
        with self.assertRaises(ValueError):
            model.fit(X)

    def test_one_dimensional_dataset(self):
        """Dataset must be two-dimensional."""
        X = np.array([1.0, 2.0, 3.0])
        model = DBSCAN(eps=0.5, min_samples=2)
        with self.assertRaises(ValueError):
            model.fit(X)

    def test_non_numeric_dataset(self):
        """Dataset must contain numerical values."""
        X = np.array([["A", "B"],["C", "D"]])
        model = DBSCAN(eps=0.5, min_samples=2)
        with self.assertRaises(ValueError):
            model.fit(X)

    def test_zero_features(self):
        """Dataset must contain at least one feature."""
        X = np.empty((5, 0))
        model = DBSCAN(eps=0.5, min_samples=2)
        with self.assertRaises(ValueError):
            model.fit(X)

        
if __name__ == "__main__":
    unittest.main()
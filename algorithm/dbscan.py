import numpy as np

class DBSCAN:
    def __init__(self, eps=0.5, min_samples=5):
        if not np.isfinite(eps) or eps <=0:
            raise ValueError("eps mus be a positive finite number")
        if not isinstance(min_samples,int) or isinstance(min_samples,bool) or min_samples <1:
            raise ValueError("min_samples must be a positive integer")
        self.eps=eps
        self.min_samples=min_samples
        self.labels_=None
        if eps <= 0:
            raise ValueError("eps must be positive")
        if min_samples < 1:
            raise ValueError("min_samples must be at least 1")

    def region_query(self, X, point_idx):
        distances=np.linalg.norm(X-X[point_idx], axis=1)
        return np.where(distances <= self.eps)[0]

    def fit(self,X):
        try:
            X=np.asanyarray(X,dtype=float)
        except (ValueError,TypeError):
            raise ValueError("X must contain numerical value")
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X.shape[0] == 0:
            raise ValueError("X cannot be empty")
        if X.shape[1] == 0:
            raise ValueError("X must contain at least one feature")
        if not np.all(np.isfinite(X)):
            raise ValueError("X cannot contain NaN or infinity")
        
        n=len(X)
        labels=np.full(n,-2)

        cluster_id=0

        for px in range(n):
            if labels[px]!=-2:
                continue

            neighbors=self.region_query(X, px)

            if len(neighbors)<self.min_samples:
                labels[px]=-1
                continue

            labels[px]=cluster_id
            seeds=list(neighbors)

            i=0
            while i<len(seeds):
                neighbor_idx=seeds[i]

                if labels[neighbor_idx]==-1:
                    labels[neighbor_idx]=cluster_id

                if labels[neighbor_idx]!=-2:
                    i+=1
                    continue

                labels[neighbor_idx]=cluster_id

                new_neighbors=self.region_query(X, neighbor_idx)
                if len(new_neighbors)>=self.min_samples:
                    seeds.extend(new_neighbors)

                i+=1

            cluster_id+=1
        self.labels_=labels
        return self

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_
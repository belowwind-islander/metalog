import pandas as pd
import numpy as np
import warnings
import math 

class Metalog:
    def __init__(self, k_terms, bounds=None):
        #Validate k_terms 
        if not isinstance(k_terms, int):
            raise TypeError(f"k_terms must be an integer, got {type(k_terms)}.")
        
        if k_terms < 2:
            raise ValueError(f"k_terms must be at least 2, got {k_terms}.")
        
        if k_terms > 16: 
            warnings.warn(
                f"Warning: Large number of terms (k_terms={k_terms}) can lead to numerical instability during fitting.",
                UserWarning
                )
        
        #Validate bounds if given
        if bounds is not None: 
            if len(bounds) != 2:
                raise ValueError(f"bounds must be a list/tuple of [lower, upper], got {len(bounds)}.")
            if bounds[0] >= bounds[1]:
                raise ValueError(f"Invalid bounds: bounds[0] must be lower than bounds[1]. Got lower bound: {bounds[0]} and upper bound: {bounds[1]}.")
            #Make bounds a tuple for immutability
            bounds = tuple(bounds)
            
        self.k_terms = k_terms
        self.bounds = bounds
        self.coefficients = None
        self._is_fitted = False
        
    def __repr__(self):
        # if self._is_fitted:
        #     return f"Metalog(k_terms={self.k_terms}, bounds={self.bounds}, coefficients={self.coefficients})"
        return f"Metalog(k_terms={self.k_terms}, bounds={self.bounds}, fitted={self._is_fitted})"
    
    def _check_is_fitted(self):
        if not self._is_fitted:
            raise ValueError("Metalog object has not been fitted. Call fit() or load_params() first.")
    
    def _create_basis_matrix(self, yy):
        YY = np.zeros((len(yy), self.k_terms))
        YY[:, 0] = 1
        
        log_odds = np.log(yy/(1-yy))
        YY[:, 1] = log_odds
        
        if self.k_terms >= 3:
            yy_center = yy - 0.5
            YY[:, 2] = yy_center * log_odds
            
        if self.k_terms >= 4:
            YY[:, 3] = yy_center
            
        if self.k_terms >= 5:
            for kk in range(5, self.k_terms + 1):
                if kk % 2 == 1:  # Odd
                    YY[:, kk-1] = yy_center ** ((kk - 1)/2)
                else:  # Even
                    YY[:, kk-1] = (yy_center ** (kk/2 - 1)) * log_odds
        
        return YY
    
    def _solve_coefficients(self, YY, zz, solver):
        if solver == 'lstsq':
            from scipy.linalg import lstsq
            aa, residuals, rank, ss = lstsq(YY, zz)
        
        ## Fastest
        elif solver == 'normal':
            from scipy.linalg import solve
            aa = solve(YY.T @ YY, YY.T @ zz )
            
        ## QR Decomposition
        elif solver == 'qr': 
            from scipy.linalg import qr, solve_triangular
            QQ, RR = qr(YY, mode = 'economic')
            aa = solve_triangular(RR, QQ.T @ zz)
            
        elif solver == 'svd': 
            from scipy.linalg import svd
            UU, ss, Vt = svd(YY, full_matrices = False)
            
            ss_inv = np.where(ss > 1e-10, 1/ss, 0)
            
            aa = Vt.T @ (ss_inv * (UU.T @ zz))
        
        else: 
            raise ValueError(f"Unknown solver: {solver}")
        
        return aa 
            
            
                
    def fit(self, data, max_points=200, min_percentile=0.005, max_percentile=0.995, step=0.005, solver = 'lstsq'):
        n = len(data)
        ##Ensure np.array datatype
        if n < self.k_terms:
            raise ValueError(f"Number of data points (n = {n}) is less than number of parameters to be estimated (k={self.k_terms}).")
        if not isinstance(data, np.ndarray):
            if isinstance(data, pd.Series):
                data = data.to_numpy()
            else:
                data = np.array(data)
                
        ## Parsing YY values (percentiles) and x values (quantiles)
        if n >= max_points:
            yy = np.linspace(min_percentile, max_percentile, int((max_percentile - min_percentile)/step) + 1)
            xx = np.quantile(data, yy)
        else:
            yy = np.arange(1, n) / n
            xx = np.sort(data)[:-1]
            
        ## Creating matrix YY 
        YY = self._create_basis_matrix(yy)
        
        ## Creating z vectors 
        ## Unbounded
        if self.bounds is None:
            zz = xx
        ## Lower bounded 
        elif (self.bounds[0] != -math.inf) & (self.bounds[1] == math.inf):
            zz = np.log(xx - self.bounds[0])
        
        ## Upper bounded 
        elif (self.bounds[0] == -math.inf) & (self.bounds[1] != math.inf):
            zz = -np.log(self.bounds[1] - xx)
            
        ## Bounded 
        else:
            zz = np.log((xx - self.bounds[0]) / (self.bounds[1] - xx))
            
        ## Calculating coefficents
        self.coefficients = self._solve_coefficients(YY, zz, solver)
        self._is_fitted = True 
        
        print(f"Metalog with {self.k_terms} terms successfully fitted! \n")
        print(f"Coefficents:")
        print(self.coefficients)
        
        return self
        
        
            

        
        
        
        
        
        

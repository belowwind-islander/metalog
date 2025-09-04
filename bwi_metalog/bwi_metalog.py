import pandas as pd
import numpy as np
import warnings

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
        self.inverse_method = "base"
        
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
    
    def _g_even(yy, kk):
        return np.log(yy/(1-yy)) * ((yy - 0.5) ** (kk/2 - 1))
                

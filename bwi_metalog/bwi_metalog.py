import pandas as pd
import numpy as np
import warnings

class Metalog:
    def __init__(self, n_terms, bounds=None):
        #Validate n_terms 
        if not isinstance(n_terms, int):
            raise TypeError(f"n_terms must be an integer, got {type(n_terms)}.")
        
        if n_terms < 2:
            raise ValueError(f"n_terms must be at least 2, got {n_terms}.")
        
        if n_terms > 16: 
            warnings.warn(
                f"Warning: Large number of terms (n_terms={n_terms}) can lead to numerical instability during fitting.",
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
            
        self.n_terms = n_terms
        self.bounds = bounds
        self.coefficients = None
        self._is_fitted = False
        self.inverse_method = "base"
        
    def __repr__(self):
        # if self._is_fitted:
        #     return f"Metalog(n_terms={self.n_terms}, bounds={self.bounds}, coefficients={self.coefficients})"
        return f"Metalog(n_terms={self.n_terms}, bounds={self.bounds}, fitted={self._is_fitted})"
    
    def _check_is_fitted():
        if not self._is_fitted:
            raise ValueError("Metalog object has not been fitted. Call fit() or load_params() first.")
        
    def _g2(yy):
        return np.log(yy/(1-yy))
    
    def _g3(yy):
        return (yy - 0.5)*np.log(yy/(1-yy))
    
    def _g4(yy):
        return yy-0.5
    
    def _g_odd(yy, kk):
        return (yy - 0.5) ** ((kk-1)/2)
    
    def _g_even(yy, kk):
        return np.log(yy/(1-yy)) * ((yy - 0.5) ** (kk/2 - 1))
                

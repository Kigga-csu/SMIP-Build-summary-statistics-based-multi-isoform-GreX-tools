import numpy as np
import warnings

try:
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri
    from rpy2.robjects.packages import importr
    numpy2ri.activate()
    RPY2_AVAILABLE = True
except ImportError:
    RPY2_AVAILABLE = False

def generate_pseudo_data(R, C):
    """
    Converts summary statistics (R, C) into pseudo individual-level data (X_tilde, Y_tilde)
    so that they can be seamlessly fed into standard R packages (like SGL or glmnet) 
    that strictly require original (X, Y) matrices.
    
    Mathematical Justification:
    R = X^T X  (p x p)
    C = X^T Y  (p x K)
    
    Since R is Positive Semi-Definite, we use eigenvalue decomposition R = U D U^T
    Let X_tilde = D^{1/2} U^T. Then X_tilde^T X_tilde = U D^{1/2} D^{1/2} U^T = R
    To satisfy X_tilde^T Y_tilde = C, we solve U D^{1/2} Y_tilde = C  =>  Y_tilde = D^{-1/2} U^T C
    """
    from scipy.linalg import eigh
    # Add a microscopic ridge to ensure strict positive definiteness
    R_safe = R + 1e-6 * np.eye(R.shape[0])
    vals, vecs = eigh(R_safe)
    
    # Clip negative eigenvalues to 0 just in case
    vals = np.maximum(vals, 0)
    
    D_half = np.diag(np.sqrt(vals))
    D_inv_half = np.diag(1.0 / (np.sqrt(vals) + 1e-8))
    
    X_tilde = D_half @ vecs.T
    Y_tilde = D_inv_half @ vecs.T @ C
    
    return X_tilde, Y_tilde

def fit_sgl_r(R, C, groups, alpha, lambda_penalty):
    """
    Calls R's official `SGL` package via rpy2 to perform Sparse-Group Lasso.
    This guarantees peer-reviewed numerical stability.
    
    alpha: blending parameter between L1 and Group lasso.
    lambda_penalty: overall penalty weight.
    groups: list or array of group assignments for each SNP.
    """
    if not RPY2_AVAILABLE:
        raise ImportError("rpy2 is required but not installed. Please `pip install rpy2`.")
        
    try:
        sgl = importr('SGL')
    except Exception as e:
        raise ImportError("R package 'SGL' is not installed in your R environment. "
                          "Please run install.packages('SGL') in R.") from e
        
    X_tilde, Y_tilde = generate_pseudo_data(R, C)
    
    p, K = C.shape
    B = np.zeros((p, K))
    
    # 1-based indexing for R
    r_groups = ro.IntVector(np.array(groups) + 1)
    
    for k in range(K):
        y_k = Y_tilde[:, k]
        # Data format for SGL: list(x=X, y=y)
        data = ro.ListVector({'x': X_tilde, 'y': y_k})
        
        # Fit SGL model
        fit = sgl.SGL(data, r_groups, type="linear", alpha=alpha, nlam=1, 
                      lambdas=ro.FloatVector([lambda_penalty]))
        
        # Extract coefficients (ignoring intercept if applicable, SGL beta usually doesn't include intercept in beta matrix)
        coefs = np.array(fit.rx2('beta'))
        B[:, k] = coefs.flatten()
        
    return B

def fit_susie_rss_r(R, Z_scores, n_samples):
    """
    Calls R's `susieR::susie_rss` for gold-standard summary-based fine mapping.
    This replaces any hand-rolled Bayesian Variational Inference.
    """
    if not RPY2_AVAILABLE:
        raise ImportError("rpy2 is required but not installed.")
        
    try:
        susie = importr('susieR')
    except Exception as e:
        raise ImportError("R package 'susieR' is not installed. "
                          "Please install it in R.") from e
        
    p, K = Z_scores.shape
    B = np.zeros((p, K))
    PIP = np.zeros((p, K)) # Posterior Inclusion Probabilities
    
    for k in range(K):
        z_k = Z_scores[:, k]
        # Run susie_rss natively
        fit = susie.susie_rss(z_k, R, n=n_samples)
        
        # Extract posterior mean and PIP via a custom inline R function
        r_extract = ro.r('''
            function(f) { 
                # coef(f) usually returns intercept as first element, remove it
                b <- coef(f)[-1] 
                pip <- f$pip
                list(pip=pip, beta=b) 
            }
        ''')
        stats = r_extract(fit)
        
        PIP[:, k] = np.array(stats.rx2('pip'))
        B[:, k] = np.array(stats.rx2('beta'))
        
    return B, PIP

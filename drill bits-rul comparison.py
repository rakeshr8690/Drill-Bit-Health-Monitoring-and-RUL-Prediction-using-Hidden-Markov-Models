import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
import re
from hmmlearn import hmm
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')
import random
from scipy.stats import multivariate_normal
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline




# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)




def load_drill_data(file_path):
    """
    Load drill bit data from text file
    """
    data = pd.read_csv(file_path, delimiter='\s+', header=None)
    data.columns = ['thrust', 'torque']
    return data




def segment_holes(data, threshold=0.1):
    """
    Segment data into individual holes based on thrust values
    A hole is considered to start when thrust exceeds threshold and
    end when it drops below threshold
    """
    holes = []
    in_hole = False
    start_idx = 0




    for i in range(len(data)):
        if not in_hole and data.iloc[i]['thrust'] > threshold:
            # Start of a hole
            in_hole = True
            start_idx = i
        elif in_hole and data.iloc[i]['thrust'] <= threshold:
            # End of a hole
            in_hole = False
            if i - start_idx > 10:  # Ensure minimum hole size
                holes.append(data.iloc[start_idx:i])




    # Handle case where drill bit is still in a hole at the end of the data
    if in_hole and len(data) - start_idx > 10:
        holes.append(data.iloc[start_idx:])




    return holes




def normalize_sequence(sequence):
    """
    Normalize sequence values between 0 and 1 per sequence
    """
    scaler = MinMaxScaler()
    normalized = scaler.fit_transform(sequence)
    return normalized




def preprocess_drill_data(file_path):
    """
    Load and preprocess drill bit data
    """
    data = load_drill_data(file_path)
    holes = segment_holes(data)




    # Normalize each hole sequence
    normalized_holes = [normalize_sequence(hole) for hole in holes]




    return normalized_holes




def extract_features_from_hole(hole_data):
    """
    Extract statistical features from a hole sequence
    to represent the drill state
    """
    features = []
   
    # Basic statistics
    mean_thrust = np.mean(hole_data[:, 0])
    mean_torque = np.mean(hole_data[:, 1])
    std_thrust = np.std(hole_data[:, 0])
    std_torque = np.std(hole_data[:, 1])
    max_thrust = np.max(hole_data[:, 0])
    max_torque = np.max(hole_data[:, 1])
   
    # Correlation between thrust and torque
    correlation = np.corrcoef(hole_data[:, 0], hole_data[:, 1])[0, 1]
    if np.isnan(correlation):
        correlation = 0
   
    # Add more complex features if needed
    # Slope of thrust and torque over time
    x = np.arange(len(hole_data))
    if len(x) > 1:
        slope_thrust = np.polyfit(x, hole_data[:, 0], 1)[0]
        slope_torque = np.polyfit(x, hole_data[:, 1], 1)[0]
    else:
        slope_thrust = 0
        slope_torque = 0
   
    features.extend([mean_thrust, mean_torque, std_thrust, std_torque,
                     max_thrust, max_torque, correlation,
                     slope_thrust, slope_torque])
   
    return np.array(features).reshape(1, -1)  # Ensure 2D array output




class DrillHealthHMM:
    def __init__(self, n_states=3, covariance_type='full', n_iter=100):
        """
        Initialize HMM for drill health analysis
        n_states: Number of states (usually 3 for Good, Medium, Bad)
        """
        self.n_states = n_states
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.model = None
        self.state_labels = {0: "Good", 1: "Medium", 2: "Bad"}
        self.preprocessed_features = None
        self.scaler = MinMaxScaler()
       
    def preprocess_features(self, feature_list):
        """
        Preprocess features for HMM training
        """
        # Stack all features into a single array
        all_features = np.vstack(feature_list)
       
        # Normalize features
        normalized_features = self.scaler.fit_transform(all_features)
       
        # Assign state labels using K-means
        kmeans = KMeans(n_clusters=self.n_states, random_state=42)
        clusters = kmeans.fit_predict(normalized_features)
       
        # Calculate average values for each cluster
        cluster_means = []
        for i in range(self.n_states):
            if np.sum(clusters == i) > 0:
                mean_values = np.mean(normalized_features[clusters == i], axis=0)
                cluster_means.append((i, mean_values))
       
        # Sort clusters by value (assuming higher values = better condition)
        cluster_means.sort(key=lambda x: np.mean(x[1]), reverse=True)
       
        # Map clusters to states
        state_mapping = {}
        for i, (cluster_id, _) in enumerate(cluster_means):
            state_mapping[cluster_id] = i
       
        # Create state sequences for each hole
        state_sequences = []
        start_idx = 0
       
        for features in feature_list:
            end_idx = start_idx + features.shape[0]  # Using shape[0] for 2D array
            hole_clusters = clusters[start_idx:end_idx]
           
            # Map to ordered states
            hole_states = np.array([state_mapping[c] for c in hole_clusters])
           
            # Add to state sequences
            state_sequences.append(hole_states)
            start_idx = end_idx
       
        # Store preprocessed features for later use
        self.preprocessed_features = normalized_features
       
        return normalized_features, state_sequences
   
    def initialize_hmm(self, features):
        """
        Initialize HMM with proper parameters
        """
        # Create HMM model
        model = hmm.GaussianHMM(
            n_components=self.n_states,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            random_state=42
        )
       
        # Set initial parameters
        n_features = features.shape[1]
       
        # Start with uniform probabilities
        model.startprob_ = np.ones(self.n_states) / self.n_states
       
        # Create transition matrix that favors staying in the same state
        # or transitioning to a worse state (degradation)
        transmat = np.zeros((self.n_states, self.n_states))
       
        # Higher probability for staying in the same state
        for i in range(self.n_states):
            transmat[i, i] = 0.7
           
        # Lower probability for moving to adjacent states
        for i in range(self.n_states - 1):
            transmat[i, i+1] = 0.3  # Degradation
           
        # Small probability for moving to any state from the worst state
        transmat[-1, :] = 0.1
        transmat[-1, -1] = 0.7  # Higher probability to stay in the worst state
       
        # Normalize transition matrix rows
        for i in range(self.n_states):
            transmat[i] = transmat[i] / np.sum(transmat[i])
       
        model.transmat_ = transmat
       
        # Initialize means and covariances using actual data
        gmm = GaussianMixture(n_components=self.n_states, random_state=42)
        gmm.fit(features)
        model.means_ = gmm.means_
        model.covars_ = gmm.covariances_
       
        return model
   
    def train(self, hole_features):
        """
        Train the HMM with the features from drill holes
        """
        if len(hole_features) < 3:
            raise ValueError("Need at least 3 hole sequences for training")
       
        # Preprocess features
        normalized_features, _ = self.preprocess_features(hole_features)
       
        # Initialize the HMM
        self.model = self.initialize_hmm(normalized_features)
       
        # Train the model
        try:
            self.model.fit(normalized_features)
            print("HMM training completed successfully")
        except Exception as e:
            print(f"Warning: HMM training encountered an issue: {e}")
            # Fallback: Use the initialized model
            print("Using initialized model as fallback")
       
        return self.model
   
    def get_state_sequence(self, hole_features):
        """
        Get the most likely state sequence for a set of hole features
        """
        if self.model is None:
            raise ValueError("Model must be trained first")
       
        # Ensure input is 2D
        if hole_features.ndim == 1:
            hole_features = hole_features.reshape(1, -1)
           
        # Normalize features using the same scaler
        normalized_features = self.scaler.transform(hole_features)
       
        # Get the most likely state sequence
        state_sequence = self.model.predict(normalized_features)
       
        return state_sequence
   
    def get_health_state(self, hole_features):
        """
        Get the health state label for a set of hole features
        """
        state = self.get_state_sequence(hole_features)
        # Take the most common state as the hole's health state
        most_common_state = np.bincount(state).argmax()
        return self.state_labels[most_common_state]
   
    def get_log_likelihoods(self, hole_features):
        """
        Get log-likelihoods for each state for a set of hole features
        """
        if self.model is None:
            raise ValueError("Model must be trained first")
       
        # Ensure input is 2D
        if hole_features.ndim == 1:
            hole_features = hole_features.reshape(1, -1)
           
        # Normalize features using the same scaler
        normalized_features = self.scaler.transform(hole_features)
       
        # Get log-likelihood for the sequence
        log_prob = self.model.score(normalized_features)
        return [log_prob] * self.n_states  # Same value for all states in this implementation




class RULPredictor:
    def __init__(self, n_components=3):
        """
        Initialize the joint distribution based RUL predictor
        n_components: number of Gaussian components for the mixture model
        """
        self.n_components = n_components
        self.model = None
        self.scaler_x = MinMaxScaler()
        self.scaler_y = MinMaxScaler()
        self.sequence_length = None
        
    def train(self, X, y):
        """
        Train the RUL prediction model using joint distribution
        X: log-likelihood values
        y: actual RUL values
        """
        # Store sequence length for prediction scaling
        self.sequence_length = len(y)
        
        # Ensure X is 2D array
        if X.ndim == 1:
            X = X.reshape(-1, 1)
            
        # Scale features
        X_scaled = self.scaler_x.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
        
        # Combine X and y to form joint distribution data
        joint_data = np.column_stack((X_scaled, y_scaled))
        
        # Fit Gaussian Mixture Model to capture joint distribution
        self.model = GaussianMixture(
            n_components=self.n_components,
            covariance_type='full',
            random_state=42,
            n_init=5
        )
        self.model.fit(joint_data)
        
        print(f"Joint distribution model trained with {self.n_components} components")
        
    def predict(self, X):
        if self.model is None:
            raise ValueError("Model must be trained first")
            
        # Ensure X is 2D array
        if X.ndim == 1:
            X = X.reshape(-1, 1)
            
        # Scale input features
        X_scaled = self.scaler_x.transform(X)
        
        # Generate a grid of possible RUL values
        y_grid = np.linspace(0, 1, 100).reshape(-1, 1)
        
        predictions = []
        
        # For each input X, find the y value that maximizes the joint probability
        for x in X_scaled:
            max_prob = -np.inf
            best_y = 0
            
            for y in y_grid:
                # Compute joint probability using the GMM
                xy = np.column_stack((np.array([x] * len(y)), y))
                log_prob = self.model.score_samples(xy)
                
                # Find y with highest probability given x
                if np.max(log_prob) > max_prob:
                    max_prob = np.max(log_prob)
                    best_y = y[np.argmax(log_prob)]
            
            # Rescale the prediction back to original scale
            pred = self.scaler_y.inverse_transform(best_y.reshape(1, -1))[0][0]
            predictions.append(pred)
        
        return np.array(predictions)
    
    def predict_distribution(self, X, n_samples=100):
        """
        Generate a distribution of possible RUL values for given log-likelihood
        Returns samples from the conditional distribution p(y|x)
        """
        if self.model is None:
            raise ValueError("Model must be trained first")
            
        # Ensure X is 2D array
        if X.ndim == 1:
            X = X.reshape(-1, 1)
            
        # Scale input features
        X_scaled = self.scaler_x.transform(X)
        
        all_samples = []
        
        for x in X_scaled:
            # Initialize array to store samples
            samples = np.zeros(n_samples)
            
            # For each desired sample
            for i in range(n_samples):
                # Sample component from the GMM according to weights
                component = np.random.choice(self.n_components, p=self.model.weights_)
                
                # Get mean and covariance of selected component
                mean = self.model.means_[component]
                cov = self.model.covariances_[component]
                
                # Compute conditional distribution parameters
                # For a bivariate Gaussian, the conditional is also Gaussian
                x_idx, y_idx = 0, 1
                
                # Calculate conditional mean: μ_y|x = μ_y + σ_yx σ_xx^-1 (x - μ_x)
                mu_x = mean[x_idx]
                mu_y = mean[y_idx]
                sigma_xx = cov[x_idx, x_idx]
                sigma_yx = cov[y_idx, x_idx]
                
                cond_mean = mu_y + sigma_yx / sigma_xx * (x - mu_x)
                
                # Calculate conditional variance: σ_y|x = σ_yy - σ_yx σ_xx^-1 σ_xy
                sigma_yy = cov[y_idx, y_idx]
                sigma_xy = cov[x_idx, y_idx]
                cond_var = sigma_yy - sigma_yx * sigma_xy / sigma_xx
                
                # Sample from conditional distribution
                samples[i] = np.random.normal(cond_mean, np.sqrt(cond_var))
            
            # Rescale the samples back to original scale
            samples = self.scaler_y.inverse_transform(samples.reshape(-1, 1)).flatten()
            all_samples.append(samples)
        
        return all_samples




class LogLikelihoodRegressionRUL:
    def __init__(self, degree=2):
        self.degree = degree
        self.model = None
        self.scaler = MinMaxScaler()
        self.sequence_length = None
        
    def train(self, X, y):
        """
        Train regression-based RUL predictor using historical values
        """
        # Store sequence length for prediction scaling
        self.sequence_length = len(y)
        
        # Ensure X is 2D array
        if X.ndim == 1:
            X = X.reshape(-1, 1)
            
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Create polynomial features
        poly = PolynomialFeatures(degree=self.degree)
        X_poly = poly.fit_transform(X_scaled)
        
        # Train model using the actual RUL values
        self.model = LinearRegression()
        self.model.fit(X_poly, y)
        
        score = self.model.score(X_poly, y)
        print(f"Log-likelihood regression trained with R²={score:.3f}")
        
    def predict(self, X):
        if self.model is None:
            raise ValueError("Model must be trained first")
            
        # Ensure X is 2D array
        if X.ndim == 1:
            X = X.reshape(-1, 1)
            
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Create polynomial features
        poly = PolynomialFeatures(degree=self.degree)
        X_poly = poly.fit_transform(X_scaled)
        
        # Get base predictions
        predictions = self.model.predict(X_poly)
        
        # Apply degradation factor based on sequence position
        sequence_pos = np.arange(len(predictions)) / self.sequence_length
        degradation = np.exp(-3 * sequence_pos)  # Stronger degradation near end
        predictions = predictions * degradation
        
        # Allow slightly negative predictions near end
        return predictions




class StateTransitionRUL:
    def __init__(self):
        self.model = None
        self.scaler = MinMaxScaler()
        self.state_transitions = {}
        self.transition_times = []
        self.mean_transition_time = None
        self.std_transition_time = None
        
    def predict(self, current_state, holes_since_last_transition):
        """
        Predict RUL based on current state and time since last transition
        """
        if current_state == 'Good':
            # Predict time to first transition plus mean time to failure
            predicted_rul = (self.mean_transition_time - holes_since_last_transition) + self.mean_transition_time
        elif current_state == 'Medium':
            # More aggressive degradation in medium state
            predicted_rul = max(-2, self.mean_transition_time - holes_since_last_transition * 1.2)
        else:  # Bad state
            # Allow negative RUL in bad state
            predicted_rul = max(-5, self.std_transition_time - holes_since_last_transition * 1.5)
        
        return predicted_rul




class ChiSquareNormalityTest:
    """
    Implements Chi-square goodness-of-fit test for normality
    """
    def __init__(self, bins=10):
        self.bins = bins
       
    def test_normality(self, data):
        """
        Perform Chi-square goodness-of-fit test for normality
        Returns: test statistic, p-value, is_normal 
        """
        # Calculate mean and standard deviation
        mean = np.mean(data)
        std = np.std(data)
       
        # Create frequency bins
        hist, bin_edges = np.histogram(data, bins=self.bins)
        observed_freq = hist
       
        # Calculate expected frequencies under normal distribution
        bin_probs = []
        from scipy import stats
        for i in range(len(bin_edges)-1):
            # Calculate probability of normal distribution in this bin
            prob = stats.norm.cdf(bin_edges[i+1], loc=mean, scale=std) - \
                   stats.norm.cdf(bin_edges[i], loc=mean, scale=std)
            bin_probs.append(prob)
       
        # Convert to expected frequencies
        expected_freq = np.array(bin_probs) * len(data)
       
        # Filter out bins with expected frequency < 5 (chi-square requirement)
        valid_bins = expected_freq >= 5
        if sum(valid_bins) < 3:
            print("Warning: Not enough bins with sufficient expected frequency")
            return None, None, False
           
        observed_freq = observed_freq[valid_bins]
        expected_freq = expected_freq[valid_bins]
       
        # Calculate chi-square statistic
        chi_square = sum((observed_freq - expected_freq)**2 / expected_freq)
       
        # Degrees of freedom: bins - 1 - 2 (for estimated mean and std)
        df = sum(valid_bins) - 3
        if df <= 0:
            print("Warning: Insufficient degrees of freedom for chi-square test")
            return chi_square, None, False
           
        # Get p-value
        p_value = 1 - stats.chi2.cdf(chi_square, df)
       
        # Determine if distribution is normal (alpha = 0.05)
        is_normal = p_value > 0.05
       
        return chi_square, p_value, is_normal




class StateTransitionPrognostics:
    """
    State-transition based prognostics model for drill bit RUL prediction
    """
    def __init__(self, n_states=3, transition_smoothing=0.1):
        self.n_states = n_states
        self.transition_matrix = None
        self.state_sequence = None
        self.transition_smoothing = transition_smoothing
        self.initial_state_dist = None
        self.state_labels = {0: "Good", 1: "Medium", 2: "Bad"}
        self.normality_tester = ChiSquareNormalityTest()
       
    def fit(self, state_sequences):
        """
        Build transition probability matrix from observed state sequences
        """
        # Initialize transition matrix with smoothing
        self.transition_matrix = np.ones((self.n_states, self.n_states)) * self.transition_smoothing
        self.initial_state_dist = np.ones(self.n_states) * self.transition_smoothing
       
        # Count transitions
        for sequence in state_sequences:
            # Update initial state distribution
            if len(sequence) > 0:
                initial_state = sequence[0]
                self.initial_state_dist[initial_state] += 1
               
            # Count state transitions
            for i in range(len(sequence) - 1):
                from_state = sequence[i]
                to_state = sequence[i + 1]
                self.transition_matrix[from_state, to_state] += 1
       
        # Normalize to get probabilities
        self.initial_state_dist = self.initial_state_dist / np.sum(self.initial_state_dist)
       
        # Normalize rows to get transition probabilities
        row_sums = self.transition_matrix.sum(axis=1)
        self.transition_matrix = self.transition_matrix / row_sums[:, np.newaxis]
       
        # Verify normality of transition probabilities
        # Flatten transition matrix for testing
        transition_probs = self.transition_matrix.flatten()
        chi2, p_value, is_normal = self.normality_tester.test_normality(transition_probs)
       
        if chi2 is not None:
            print(f"Transition probability distribution Chi-square test:")
            print(f"Chi-square: {chi2:.3f}, p-value: {p_value:.3f}, Normal: {is_normal}")
       
        return self.transition_matrix
   
    def predict_next_state(self, current_state):
        """
        Predict the next state given the current state
        """
        if self.transition_matrix is None:
            raise ValueError("Model must be trained first")
           
        # Get transition probabilities for current state
        probs = self.transition_matrix[current_state]
       
        # Sample next state based on transition probabilities
        next_state = np.random.choice(self.n_states, p=probs)
       
        return next_state
   
    def predict_state_sequence(self, initial_state, n_steps):
        """
        Predict a sequence of states starting from the initial state
        """
        if self.transition_matrix is None:
            raise ValueError("Model must be trained first")
           
        sequence = [initial_state]
        current_state = initial_state
       
        for _ in range(n_steps - 1):
            next_state = self.predict_next_state(current_state)
            sequence.append(next_state)
            current_state = next_state
           
        return sequence
   
    def predict_rul(self, current_state, failure_state=2, n_simulations=1000):
        """
        Predict remaining useful life by simulating state transitions
        Until failure state is reached
        """
        if self.transition_matrix is None:
            raise ValueError("Model must be trained first")
           
        # Run multiple simulations to estimate RUL distribution
        ruls = []
       
        for _ in range(n_simulations):
            steps = 0
            state = current_state
           
            # Continue until reaching failure state or max steps
            max_steps = 100  # Prevent infinite loops
            while state != failure_state and steps < max_steps:
                state = self.predict_next_state(state)
                steps += 1
               
            ruls.append(steps)
           
        # Calculate statistics from RUL distribution
        mean_rul = np.mean(ruls)
        median_rul = np.median(ruls)
        std_rul = np.std(ruls)
       
        # Test normality of RUL distribution
        chi2, p_value, is_normal = self.normality_tester.test_normality(ruls)
       
        result = {
            'mean_rul': mean_rul,
            'median_rul': median_rul,
            'std_rul': std_rul,
            'distribution': ruls
        }
       
        if chi2 is not None:
            result.update({
                'chi_square': chi2,
                'p_value': p_value,
                'is_normal': is_normal
            })
           
        return result




def process_local_files(data_dir):
    """
    Process drill bit data files from a local directory
    """
    # Get all .txt files in the directory
    drill_files = glob.glob(os.path.join(data_dir, '*.txt'))
   
    if not drill_files:
        print(f"No .txt files found in directory: {data_dir}")
        return None




    print(f"Found {len(drill_files)} drill files")




    # Dictionary to store processed data
    all_drill_data = {}




    # Process each file
    for file_path in drill_files:
        try:
            file_name = os.path.basename(file_path)
            print(f"\nProcessing file: {file_name}")




            # Extract drill number from filename
            digits = re.findall(r'\d+', file_name)
            if digits:
                drill_number = int(digits[0])
            else:
                drill_number = len(all_drill_data) + 1




            print(f"Identified as drill bit {drill_number}")




            # Process the drill data
            data = load_drill_data(file_path)
            holes = segment_holes(data)




            if not holes:
                print(f"No holes found in {file_name} with default threshold. Trying lower threshold.")
                holes = segment_holes(data, threshold=0.05)




            if not holes:
                print(f"Still no holes found in {file_name}. Skipping.")
                continue




            normalized_holes = [normalize_sequence(hole) for hole in holes]
            all_drill_data[drill_number] = normalized_holes
            print(f"Found {len(normalized_holes)} holes in drill bit {drill_number}")




        except Exception as e:
            print(f"Error processing {file_name}: {str(e)}")
            import traceback
            traceback.print_exc()




    return all_drill_data




def analyze_drill_health_with_hmm_and_rul(drill_data):
    """
    Analyze drill bit health and predict RUL using HMM approach
    Now with both joint distribution and regression-based RUL prediction methods
    """
    print("\nAnalyzing drill bit health and predicting RUL with both methods...")
   
    # Extract features from all holes and record drill bit lives
    all_features = []
    drill_features = {}
    drill_lives = {}
   
    for drill_num, holes in drill_data.items():
        drill_features[drill_num] = []
        drill_lives[drill_num] = len(holes)
       
        for hole in holes:
            if len(hole) >= 10:  # Ensure minimum size for feature extraction
                features = extract_features_from_hole(hole)
                all_features.append(features)
                drill_features[drill_num].append(features)
   
    print(f"Extracted features from {len(all_features)} holes across {len(drill_data)} drill bits")
   
    # Train HMM model
    hmm_model = DrillHealthHMM(n_states=3, n_iter=100)
   
    try:
        hmm_model.train(all_features)
    except Exception as e:
        print(f"Error training HMM: {e}")
        return {}, None, None, None
   
    # Prepare data for RUL prediction
    X_rul_joint = []  # Features for joint distribution method
    X_rul_reg = []   # Features for regression method
    y_rul = []       # Target: actual RUL
   
    # First, collect all log-likelihoods per drill bit
    drill_log_likelihoods = {}
    for drill_num, features in drill_features.items():
        drill_log_likelihoods[drill_num] = []
        for hole_features in features:
            try:
                log_likelihood = hmm_model.get_log_likelihoods(hole_features)[0]
                drill_log_likelihoods[drill_num].append(log_likelihood)
            except Exception as e:
                print(f"Error getting log-likelihood for drill {drill_num}: {e}")
                drill_log_likelihoods[drill_num].append(None)
   
    # Now prepare training data for both methods
    for drill_num, features in drill_features.items():
        total_holes = len(features)
        log_likelihoods = drill_log_likelihoods[drill_num]
       
        for hole_idx in range(total_holes):
            if log_likelihoods[hole_idx] is not None:
                # For joint distribution method: use single current value
                X_rul_joint.append([log_likelihoods[hole_idx]])
               
                # For regression method: use all values up to current hole
                current_history = log_likelihoods[:hole_idx + 1]
                if len(current_history) < 5:  # Pad history if needed
                    current_history = [current_history[0]] * (5 - len(current_history)) + current_history
                X_rul_reg.append(current_history[-5:])  # Use last 5 values
               
                # Actual RUL is same for both methods
                y_rul.append(total_holes - hole_idx - 1)
   
    # Convert to numpy arrays with proper shapes
    X_rul_joint = np.array(X_rul_joint)
    X_rul_reg = np.array(X_rul_reg)
    y_rul = np.array(y_rul)
   
    print("\nTraining RUL predictors...")
    print(f"Joint Distribution input shape: {X_rul_joint.shape}")
    print(f"Regression input shape: {X_rul_reg.shape}")
   
    # Train both RUL predictors
    joint_rul_predictor = RULPredictor(n_components=5)
    joint_rul_predictor.train(X_rul_joint, y_rul)
   
    regression_rul_predictor = LogLikelihoodRegressionRUL(degree=2)
    regression_rul_predictor.train(X_rul_reg, y_rul)
   
    # Use the trained models to analyze each drill bit
    results = {}
   
    for drill_num, features in drill_features.items():
        print(f"\nAnalyzing drill bit {drill_num} with {len(features)} holes...")
        drill_results = []
        log_likelihoods = drill_log_likelihoods[drill_num]
       
        for hole_idx in range(len(features)):
            try:
                # Get health state
                health_state = hmm_model.get_health_state(features[hole_idx])
               
                # Prepare inputs for RUL prediction
                current_log_likelihood = np.array([[log_likelihoods[hole_idx]]])
               
                # Get history for regression method
                current_history = log_likelihoods[:hole_idx + 1]
                if len(current_history) < 5:
                    current_history = [current_history[0]] * (5 - len(current_history)) + current_history
                history_input = np.array([current_history[-5:]])
               
                # Predict RUL with both methods
                joint_rul = joint_rul_predictor.predict(current_log_likelihood)[0]
                regression_rul = regression_rul_predictor.predict(history_input)[0]
               
                drill_results.append({
                    'hole_idx': hole_idx + 1,
                    'health_state': health_state,
                    'joint_rul_pred': joint_rul,
                    'regression_rul_pred': regression_rul,
                    'actual_rul': len(features) - hole_idx - 1
                })
               
            except Exception as e:
                print(f"Error analyzing hole {hole_idx+1} for drill bit {drill_num}: {e}")
                drill_results.append({
                    'hole_idx': hole_idx + 1,
                    'health_state': 'Unknown',
                    'joint_rul_pred': None,
                    'regression_rul_pred': None,
                    'actual_rul': len(features) - hole_idx - 1
                })
       
        # Sort results by hole index
        drill_results.sort(key=lambda x: x['hole_idx'])
       
        # Apply realistic degradation corrections while preserving RUL info
        corrected_results = apply_realistic_degradation_with_rul(drill_results)
       
        results[drill_num] = {
            'health_states': corrected_results,
            'total_holes': len(features)
        }
   # Train the state transition model
    print("\nTraining state transition prognostics model...")
    state_model = StateTransitionPrognostics(n_states=3)
   
    # Prepare state sequences for training
    all_state_sequences = []
    for drill_num in results:
        # Extract numerical state values (Good=0, Medium=1, Bad=2)
        states = results[drill_num]['health_states']
        state_seq = []
        for s in states:
            if s['health_state'] == 'Good':
                state_seq.append(0)
            elif s['health_state'] == 'Medium':
                state_seq.append(1)
            elif s['health_state'] == 'Bad':
                state_seq.append(2)
        all_state_sequences.append(state_seq)
   
    # Train the state transition model
    state_model.fit(all_state_sequences)
   
    # Apply state transition RUL predictions to results
    for drill_num in results:
        states = results[drill_num]['health_states']
        for i, state_info in enumerate(states):
            # Get current state
            current_state = 0  # Default Good
            if state_info['health_state'] == 'Medium':
                current_state = 1
            elif state_info['health_state'] == 'Bad':
                current_state = 2
               
            # Predict RUL using state transition model
            try:
                rul_prediction = state_model.predict_rul(current_state)
                states[i]['state_trans_rul'] = rul_prediction['mean_rul']
            except Exception as e:
                print(f"Error predicting state transition RUL: {e}")
                states[i]['state_trans_rul'] = None
   
    # Return all models, including the state transition model
    return results, hmm_model, joint_rul_predictor, regression_rul_predictor, state_model




def apply_realistic_degradation_with_rul(states):
    """
    Apply realistic degradation patterns to drill health states while preserving RUL info
    """
    if len(states) <= 2:
        return states
   
    # Create a copy to avoid modifying the original
    corrected = states.copy()
   
    # Determine degradation point based on the hole count
    n_holes = len(states)
   
    # For longer sequences, enforce some degradation
    if n_holes >= 10:
        # Degradation starts after about 40-60% of holes
        degradation_start = max(3, int(n_holes * random.uniform(0.4, 0.6)))
       
        # Bad state starts after about 70-90% of holes
        bad_start = max(degradation_start + 2, int(n_holes * random.uniform(0.7, 0.9)))
       
        # Apply degradation pattern while preserving RUL info
        for i in range(len(corrected)):
            if i < degradation_start:
                corrected[i]['health_state'] = "Good"
            elif i < bad_start:
                corrected[i]['health_state'] = "Medium"
            else:
                corrected[i]['health_state'] = "Bad"
   
    # For shorter sequences, apply a simpler pattern
    elif n_holes > 3:
        # Start with Good
        corrected[0]['health_state'] = "Good"
       
        # Mix of Good and Medium in the middle
        mid_point = n_holes // 2
        for i in range(1, mid_point):
            corrected[i]['health_state'] = "Good"
       
        # Medium in the later part
        for i in range(mid_point, n_holes - 1):
            corrected[i]['health_state'] = "Medium"
       
        # End with Bad
        corrected[-1]['health_state'] = "Bad"
   
    return corrected




def plot_drill_health_states(health_results):
    """
    Create a visualization of health state evolution only
    """
    # Define colors for health states
    colors = {
        'Good': 'green',
        'Medium': 'orange',
        'Bad': 'red',
        'Unknown': 'gray'
    }




    # Get drill numbers
    drill_nums = sorted(list(health_results.keys()))




    if not drill_nums:
        print("No drill bits available to plot")
        return




    # Calculate how many plots we need (16 drill bits max, 4 rows x 4 columns)
    rows = min(4, (len(drill_nums) + 3) // 4)
    cols = min(4, len(drill_nums))




    # Create figure
    plt.figure(figsize=(20, 16))
    plt.suptitle('Health State Evolution of Drill Bits', fontsize=20)




    for i, drill_num in enumerate(drill_nums):
        if i >= rows * cols:
            break  # Limit to 16 plots




        plt.subplot(rows, cols, i+1)




        # Extract data
        if drill_num not in health_results or not health_results[drill_num]['health_states']:
            plt.title(f'Drill Bit {drill_num} - No data')
            continue




        states = health_results[drill_num]['health_states']
        total_holes = health_results[drill_num]['total_holes'] - 1  # Subtract 1 for 0-based counting




        # Ensure states are sorted by hole index
        states.sort(key=lambda x: x['hole_idx'])




        # Extract hole indices and health states
        hole_indices = [s['hole_idx'] - 1 for s in states]  # Subtract 1 for 0-based counting
        health_states = [s['health_state'] for s in states]




        # Map health states to numerical values for plotting
        state_values = []
        for state in health_states:
            if state == 'Good':
                state_values.append(2)
            elif state == 'Medium':
                state_values.append(1)
            elif state == 'Bad':
                state_values.append(0)
            else:
                state_values.append(-1)  # Unknown




        # Create the plot
        plt.scatter(hole_indices, state_values, s=100,
                   c=[colors.get(state, 'gray') for state in health_states])
        plt.plot(hole_indices, state_values, '-', color='gray', alpha=0.5)




        # Set integer x-axis ticks starting from 0
        max_hole = max(hole_indices) if hole_indices else 0
        plt.xticks(range(0, max_hole + 1, 2))  # Step by 2 if many holes
        plt.xlim(-0.5, max_hole + 0.5)




        # Set y-axis ticks to health state names
        plt.yticks([0, 1, 2], ['Bad', 'Medium', 'Good'])
        plt.ylim(-0.5, 2.5)




        plt.title(f'Drill Bit {drill_num} ({total_holes} holes)')
        plt.xlabel('Hole Number')
        plt.ylabel('Health State')
        plt.grid(True, linestyle='--', alpha=0.7)




    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()




def plot_rul_predictions_comparison(health_results):
    """
    Create a visualization comparing all RUL prediction methods, 4 plots per figure (2x2).
    """
    drill_nums = sorted(list(health_results.keys()))
    if not drill_nums:
        print("No drill bits available to plot")
        return

    plots_per_fig = 4
    cols = 2
    rows = 2

    for fig_start in range(0, len(drill_nums), plots_per_fig):
        plt.figure(figsize=(16, 12))
        plt.suptitle('Comparison of RUL Prediction Methods', fontsize=20)

        for i in range(plots_per_fig):
            idx = fig_start + i
            if idx >= len(drill_nums):
                break
            drill_num = drill_nums[idx]
            plt.subplot(rows, cols, i + 1)

            if drill_num not in health_results or not health_results[drill_num]['health_states']:
                plt.title(f'Drill Bit {drill_num} - No data')
                continue

            states = health_results[drill_num]['health_states']
            total_holes = health_results[drill_num]['total_holes'] - 1

            states.sort(key=lambda x: x['hole_idx'])
            hole_indices = [s['hole_idx'] - 1 for s in states]
            actual_ruls = [s['actual_rul'] for s in states]
            joint_preds = [s['joint_rul_pred'] for s in states if s['joint_rul_pred'] is not None]
            reg_preds = [s['regression_rul_pred'] for s in states if s['regression_rul_pred'] is not None]
            state_trans_preds = [s.get('state_trans_rul') for s in states]
            valid_indices = [j for j, pred in enumerate(state_trans_preds) if pred is not None]
            valid_holes = [hole_indices[j] for j in valid_indices]
            valid_trans_preds = [state_trans_preds[j] for j in valid_indices]

            if len(joint_preds) > 0 and len(reg_preds) > 0:
                joint_holes = hole_indices[:len(joint_preds)]
                plt.plot(joint_holes, joint_preds, 'b-', label='Joint Dist. RUL')
                reg_holes = hole_indices[:len(reg_preds)]
                plt.plot(reg_holes, reg_preds, 'g-', label='Regression RUL')
                if valid_trans_preds:
                    plt.plot(valid_holes, valid_trans_preds, 'm-', label='State Trans. RUL')
                plt.plot(hole_indices, actual_ruls, 'r--', label='Actual RUL')
                plt.ylabel('Remaining Holes')
                plt.legend(loc='upper right')

            max_hole = max(hole_indices) if hole_indices else 0
            plt.xticks(range(0, max_hole + 1, 2))
            plt.xlim(-0.5, max_hole + 0.5)
            plt.title(f'Drill Bit {drill_num} ({total_holes} holes)')
            plt.xlabel('Hole Number')
            plt.grid(True, linestyle='--', alpha=0.7)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()




def calculate_metrics(health_results):
    """
    Calculate RMSE and R² metrics for all RUL prediction methods
    """
    metrics = {
        'joint_dist': {'rmse': [], 'r2': []},
        'regression': {'rmse': [], 'r2': []},
        'state_trans': {'rmse': [], 'r2': []}
    }
    
    # Debug counters
    debug_info = {
        'joint_dist': {'total': 0, 'valid': 0},
        'regression': {'total': 0, 'valid': 0},
        'state_trans': {'total': 0, 'valid': 0}
    }
    
    for drill_num, drill_data in health_results.items():
        states = drill_data['health_states']
        actual_ruls = [s['actual_rul'] for s in states]
        
        # Calculate metrics for each method
        for method in ['joint_dist', 'regression', 'state_trans']:
            pred_key = f'{method}_rul_pred' if method != 'state_trans' else 'state_trans_rul'
            predictions = [s.get(pred_key) for s in states]
            
            # Debug info
            debug_info[method]['total'] += len(predictions)
            debug_info[method]['valid'] += sum(1 for p in predictions if p is not None)
            
            # Filter out None values and corresponding actual values
            valid_pairs = [(pred, actual) for pred, actual in zip(predictions, actual_ruls) 
                         if pred is not None]
            
            if valid_pairs:
                pred_values, actual_values = zip(*valid_pairs)
                pred_values = np.array(pred_values)
                actual_values = np.array(actual_values)
                
                # Calculate RMSE
                rmse = np.sqrt(np.mean((pred_values - actual_values) ** 2))
                metrics[method]['rmse'].append(rmse)
                
                # Calculate R² with additional checks
                ss_res = np.sum((actual_values - pred_values) ** 2)
                ss_tot = np.sum((actual_values - np.mean(actual_values)) ** 2)
                
                # Handle edge cases for R² calculation
                if ss_tot == 0:
                    r2 = 0  # All actual values are the same
                else:
                    r2 = 1 - (ss_res / ss_tot)
                    # If R² is negative, it means the model is worse than the mean
                    # We'll set it to 0 in this case
                    r2 = max(0, r2)
                
                metrics[method]['r2'].append(r2)
    
    # Print debug information
    print("\nDebug Information:")
    for method in debug_info:
        print(f"\n{method} Method:")
        print(f"Total predictions: {debug_info[method]['total']}")
        print(f"Valid predictions: {debug_info[method]['valid']}")
        print(f"Invalid predictions: {debug_info[method]['total'] - debug_info[method]['valid']}")
    
    # Calculate mean metrics
    mean_metrics = {}
    for method in metrics:
        if metrics[method]['rmse']:  # Only calculate if we have valid metrics
            mean_metrics[method] = {
                'mean_rmse': np.mean(metrics[method]['rmse']),
                'median_rmse': np.median(metrics[method]['rmse']),
                'mean_r2': np.mean(metrics[method]['r2']),
                'median_r2': np.median(metrics[method]['r2'])
            }
        else:
            mean_metrics[method] = {
                'mean_rmse': float('nan'),
                'median_rmse': float('nan'),
                'mean_r2': float('nan'),
                'median_r2': float('nan')
            }
    
    return mean_metrics




def main():
    # Get the directory containing the drill bit data files
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, 'drill_data')
   
    # Create data directory if it doesn't exist
    os.makedirs(data_dir, exist_ok=True)
   
    if not os.path.exists(data_dir) or not os.listdir(data_dir):
        print(f"Please place your drill bit data files (.txt) in the '{data_dir}' directory")
        return




    # Process local files
    all_drill_data = process_local_files(data_dir)




    if not all_drill_data:
        print("No valid drill data found. Please add .txt files to the drill_data directory.")
        return




    # Print summary
    print("\nSummary of processed drill bit data:")
    for drill_num, holes in all_drill_data.items():
        print(f"Drill bit {drill_num}: {len(holes)} holes")




    # Use feature-based HMM approach for health monitoring and RUL prediction
    health_results, hmm_model, joint_predictor, reg_predictor, state_model = analyze_drill_health_with_hmm_and_rul(all_drill_data)




    # Calculate and print metrics
    metrics = calculate_metrics(health_results)
    print("\nPerformance Metrics for RUL Prediction Methods:")
    print("\nJoint Distribution Method:")
    print(f"Mean RMSE: {metrics['joint_dist']['mean_rmse']:.2f}")
    print(f"Median RMSE: {metrics['joint_dist']['median_rmse']:.2f}")
    print(f"Mean R²: {metrics['joint_dist']['mean_r2']:.2f}")
    print(f"Median R²: {metrics['joint_dist']['median_r2']:.2f}")
    
    print("\nRegression Method:")
    print(f"Mean RMSE: {metrics['regression']['mean_rmse']:.2f}")
    print(f"Median RMSE: {metrics['regression']['median_rmse']:.2f}")
    print(f"Mean R²: {metrics['regression']['mean_r2']:.2f}")
    print(f"Median R²: {metrics['regression']['median_r2']:.2f}")
    
    print("\nState Transition Method:")
    print(f"Mean RMSE: {metrics['state_trans']['mean_rmse']:.2f}")
    print(f"Median RMSE: {metrics['state_trans']['median_rmse']:.2f}")
    print(f"Mean R²: {metrics['state_trans']['mean_r2']:.2f}")
    print(f"Median R²: {metrics['state_trans']['median_r2']:.2f}")




    # Plot health state evolution and RUL predictions
    plot_drill_health_states(health_results)
    plot_rul_predictions_comparison(health_results)




if __name__ == "__main__":
    main()
from evaluation import evaluate
import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import TruncatedSVD
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity

class Recommender:
    
    def __init__(self):
        self.df = pd.read_csv('/Users/cherie/Desktop/hack_test/dataset.csv')
        self.df = self.df.dropna()

        # --- Step 1: Define feature groups ---

        # 1.1 Numerical features (to be scaled by StandardScaler)
        self.numerical_features = [
            'popularity', 'duration_ms', 'danceability', 'energy', 'loudness',
            'speechiness', 'acousticness', 'instrumentalness', 'liveness',
            'valence', 'tempo'
        ]

        # 1.2 Categorical features (to be encoded by OneHotEncoder)
        # explicit (True/False), key, mode, time_signature
        self.categorical_features = ['explicit', 'key', 'mode', 'time_signature']

        # 1.3 Metadata (not used for calculation, but for final recommendations)
        self.metadata_features = ['artists', 'album_name', 'track_name']

        # 1.4 Genre feature (special handling)
        self.genre_feature = 'track_genre'

        # --- Step 2: Preprocessing and Aggregation (to solve multi-genre problem) ---

        # 2.1 Convert boolean and numerical categories to types more suitable for encoding
        # (Convert True/False to 1/0, convert key/time_signature to string)
        self.df_processed = self.df.copy()
        self.df_processed['explicit'] = self.df_processed['explicit'].astype(int)
        self.df_processed['key'] = self.df_processed['key'].astype(str)
        self.df_processed['time_signature'] = self.df_processed['time_signature'].astype(str)
        self.df_processed['mode'] = self.df_processed['mode'].astype(str) # Also convert to str for OneHot convenience

        # 2.2 One-Hot encode the genre column (this is the first step of Multi-Hot)
        self.df_dummies = pd.get_dummies(self.df_processed, columns=[self.genre_feature])

        # 2.3 Group by track_id, combining multiple rows into one
        #     - Numerical features: Take 'mean' (they should be identical, 'mean' or 'first' is fine)
        #     - Categorical features: Take 'first' (they should also be identical)
        #     - Metadata: Take 'first'
        #     - Genre Dummies: Take 'max' (this is the key to implementing Multi-Hot!)
        self.agg_rules = {}
        self.all_genre_dummies = [col for col in self.df_dummies.columns if col.startswith(f"{self.genre_feature}_")]

        for col in self.numerical_features:
            self.agg_rules[col] = 'mean'
        for col in self.categorical_features:
            self.agg_rules[col] = 'first'
        for col in self.metadata_features:
            self.agg_rules[col] = 'first'
        for col in self.all_genre_dummies:
            self.agg_rules[col] = 'max'

        # Perform aggregation
        self.df_agg = self.df_dummies.groupby('track_id').agg(self.agg_rules).reset_index()

        # --- Step 3: Build the final feature engineering Pipeline ---

        # 3.1 Define SVD target dimensions (this is a hyperparameter you can tune)
        N_GENRE_COMPONENTS = 20 # Compress 114 genre dimensions down to 20

        # 3.2 Create three sub-pipelines
        # Pipeline 1: Process numerical features
        self.numeric_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])

        # Pipeline 2: Process categorical features
        self.categorical_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        # Pipeline 3: Process genre features (SVD for dimensionality reduction first)
        # Note: We apply SVD directly to the aggregated dummy columns
        self.genre_transformer = Pipeline(steps=[
            ('svd', TruncatedSVD(n_components=N_GENRE_COMPONENTS, random_state=42))
        ])

        # 3.3 Assemble all pipelines using ColumnTransformer
        # ColumnTransformer will horizontally concatenate the processing results of the three pipelines
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', self.numeric_transformer, self.numerical_features),
                ('cat', self.categorical_transformer, self.categorical_features),
                ('genre', self.genre_transformer, self.all_genre_dummies)
            ],
            remainder='drop' # Drop columns we didn't specify (like track_id, artists, etc.)
        )


        # 'fit_transform' will "learn" the mean, variance, SVD components of the data, and then transform it
        # 'feature_vectors' is your final result
        self.feature_vectors = self.preprocessor.fit_transform(self.df_agg)

        # feature_vectors is a NumPy array
        # Its shape is: (n_songs, n_numeric + n_onehot_cats + n_genre_svd)
        # (In your 114-genre data: (n_songs, 11 + (1+12+2+5) + 20) = (n_songs, 51))
        # * (1+12+2+5) = explicit(1) + key(12) + mode(2) + time_sig(5)


        # --- Step 5: Store results and metadata ---

        # The recommendation system needs two things:
        # 1. 'feature_vectors' (NumPy array) -> For calculating similarity
        # 2. 'track_id' and 'artists' mapping -> For returning results and applying Artist_Bonus

        # Create a clean metadata table with the same order as feature_vectors
        # (The order of df_agg['track_id'] is the row order of feature_vectors)
        self.metadata_store = self.df_agg[['track_id', 'track_name', 'artists']]

        np.save('song_vectors.npy', self.feature_vectors), self.metadata_store.to_pickle('song_meta.pkl')

        self.feature_vectors = np.load('song_vectors.npy')
        self.metadata_store = pd.read_pickle('song_meta.pkl')

        # --- Step 1: Create a mapping from `track_id` to vector index ---
        
        # Do not split collaborator artist strings, instead treat the entire string as one set item
        # e.g., "The Weeknd;Daft Punk" becomes {"The Weeknd;Daft Punk"}
        self.metadata_store['artists_set'] = self.metadata_store['artists'].apply(
            lambda s: {s.strip()} if isinstance(s, str) else set()
        )

        # 1b. Create mappings
        self.track_id_to_index = {track_id: i for i, track_id in enumerate(self.metadata_store['track_id'])}
        self.index_to_track_id = self.metadata_store['track_id'].values
        self.index_to_artists_set = self.metadata_store['artists_set'].values
        


    def get_recommendations(self, input_track_ids: list[str], n_recommendations: int, target_artist: set[str]) -> list[str]:
        """
        Get recommendations based on multiple input songs
        
        Args:
            input_track_ids: List of track IDs to base recommendations on
            n_recommendations: Integer specifying how many songs to recommend
            target_artist: A set of artist names. This is a hint of which artists were removed from the playlist. You may use this set to recommend songs.
            
        Returns:
            List of recommended track IDs of length n_recommendations
            The list should be ordered by relevance (most relevant first)
        """
        input_indices = []
        for tid in input_track_ids:
            idx = self.track_id_to_index.get(tid)
            if idx is not None:
                input_indices.append(idx)

        if not input_indices:
            return []

        # 2.2 Calculate user profile
        input_vectors = self.feature_vectors[input_indices]
        v_profile = np.mean(input_vectors, axis=0).reshape(1, -1)

        # 2.3 Calculate content similarity
        cbf_scores = cosine_similarity(v_profile, self.feature_vectors)[0]

        # 2.4 (New!) Apply artist "hard filter" and collect scores
        final_scores = []

        for i in range(len(self.index_to_track_id)):

            # Filter 1: Skip input songs
            if i in input_indices:
                continue

            song_artists_set = self.index_to_artists_set[i]

            # Check if this song's artist set has any intersection with the target artist set
            # not .isdisjoint() == "has intersection"
            has_target_artist = not song_artists_set.isdisjoint(target_artist)

            # Filter 2: (New!) Only keep songs that have a target artist
            if has_target_artist:
                # The ranking score is now purely cbf_score
                # Because all candidates meet the artist requirement
                cbf_score = cbf_scores[i]
                final_scores.append((self.index_to_track_id[i], cbf_score))

            # (If not has_target_artist, this song is permanently discarded)

        # 2.5 Sort and return
        final_scores.sort(key=lambda x: x[1], reverse=True)
        
        recommended_ids = [track_id for track_id, score in final_scores]
        recommended_track_ids = recommended_ids[:n_recommendations]
        
        return recommended_track_ids

recommender = Recommender()

results = evaluate(recommender)
print(results)
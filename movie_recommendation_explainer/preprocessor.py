import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import defaultdict


class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.mlb = MultiLabelBinarizer()
        self.tfidf_vectorizer = TfidfVectorizer()
        self.user_movie_matrix = None
        self.movie_features = None
        self.user_features = None
        self.movie_id_to_idx = {}
        self.user_id_to_idx = {}
        self.idx_to_movie_id = {}
        self.idx_to_user_id = {}
        
    def load_and_preprocess(self, movies_df, users_df, ratings_df):
        print('正在预处理数据...')
        
        self._process_movies(movies_df)
        self._process_users(users_df)
        self._process_ratings(ratings_df)
        
        print(f'电影特征维度: {self.movie_features.shape}')
        print(f'用户-电影矩阵维度: {self.user_movie_matrix.shape}')
        
        return {
            'user_movie_matrix': self.user_movie_matrix,
            'movie_features': self.movie_features,
            'user_features': self.user_features,
            'movie_id_to_idx': self.movie_id_to_idx,
            'user_id_to_idx': self.user_id_to_idx,
            'idx_to_movie_id': self.idx_to_movie_id,
            'idx_to_user_id': self.idx_to_user_id
        }
    
    def _process_movies(self, movies_df):
        print('  处理电影特征...')
        
        movie_ids = movies_df['movie_id'].unique()
        for idx, movie_id in enumerate(movie_ids):
            self.movie_id_to_idx[movie_id] = idx
            self.idx_to_movie_id[idx] = movie_id
        
        num_movies = len(movie_ids)
        
        genre_features = self._process_genres(movies_df, num_movies)
        
        year_features = self._process_years(movies_df, num_movies)
        
        director_features = self._process_directors(movies_df, num_movies)
        
        tag_features = self._process_tags(movies_df, num_movies)
        
        self.movie_features = np.hstack([
            genre_features,
            year_features,
            director_features,
            tag_features
        ])
        
        print(f'  电影特征: 类型({genre_features.shape[1]}) + 年份({year_features.shape[1]}) + 导演({director_features.shape[1]}) + 标签({tag_features.shape[1]})')
        
    def _process_genres(self, movies_df, num_movies):
        all_genres = set()
        movies_df['genre'].apply(lambda x: all_genres.update([x.strip() for x in x.split(',')]))
        
        genre_list = sorted(list(all_genres))
        genre_to_idx = {g: i for i, g in enumerate(genre_list)}
        
        genre_features = np.zeros((num_movies, len(genre_list)))
        
        for _, row in movies_df.iterrows():
            movie_idx = self.movie_id_to_idx[row['movie_id']]
            genres = [g.strip() for g in row['genre'].split(',')]
            for genre in genres:
                if genre in genre_to_idx:
                    genre_features[movie_idx, genre_to_idx[genre]] = 1
        
        return genre_features
    
    def _process_years(self, movies_df, num_movies):
        years = movies_df['year'].values
        
        current_year = 2024
        decade_features = np.zeros((num_movies, 10))
        
        for i, year in enumerate(years):
            decade = (year - 1950) // 10
            decade_idx = max(0, min(9, decade))
            decade_features[i, decade_idx] = 1
        
        year_normalized = (years - years.min()) / (years.max() - years.min())
        year_normalized = year_normalized.reshape(-1, 1)
        
        return np.hstack([decade_features, year_normalized])
    
    def _process_directors(self, movies_df, num_movies):
        all_directors = set()
        movies_df['director'].apply(lambda x: all_directors.update([d.strip() for d in x.split(',')]))
        
        director_counts = defaultdict(int)
        for _, row in movies_df.iterrows():
            for d in row['director'].split(','):
                director_counts[d.strip()] += 1
        
        popular_directors = [d for d, cnt in director_counts.items() if cnt >= 1]
        director_list = sorted(popular_directors)
        director_to_idx = {d: i for i, d in enumerate(director_list)}
        
        director_features = np.zeros((num_movies, len(director_list)))
        
        for _, row in movies_df.iterrows():
            movie_idx = self.movie_id_to_idx[row['movie_id']]
            directors = [d.strip() for d in row['director'].split(',')]
            for director in directors:
                if director in director_to_idx:
                    director_features[movie_idx, director_to_idx[director]] = 1
        
        return director_features
    
    def _process_tags(self, movies_df, num_movies):
        all_tags = set()
        movies_df['tags'].apply(lambda x: all_tags.update([t.strip() for t in str(x).split(',') if t]))
        
        tag_counts = defaultdict(int)
        for _, row in movies_df.iterrows():
            for t in str(row['tags']).split(','):
                if t.strip():
                    tag_counts[t.strip()] += 1
        
        popular_tags = [t for t, cnt in tag_counts.items() if cnt >= 1]
        tag_list = sorted(popular_tags)
        tag_to_idx = {t: i for i, t in enumerate(tag_list)}
        
        tag_features = np.zeros((num_movies, len(tag_list)))
        
        for _, row in movies_df.iterrows():
            movie_idx = self.movie_id_to_idx[row['movie_id']]
            tags = [t.strip() for t in str(row['tags']).split(',') if t.strip()]
            for tag in tags:
                if tag in tag_to_idx:
                    tag_features[movie_idx, tag_to_idx[tag]] = 1
        
        return tag_features
    
    def _process_users(self, users_df):
        print('  处理用户特征...')
        
        user_ids = users_df['user_id'].unique()
        for idx, user_id in enumerate(user_ids):
            self.user_id_to_idx[user_id] = idx
            self.idx_to_user_id[idx] = user_id
        
        num_users = len(user_ids)
        
        gender_encoder = LabelEncoder()
        users_df['gender_encoded'] = gender_encoder.fit_transform(users_df['gender'])
        
        scaler = StandardScaler()
        users_df['age_normalized'] = scaler.fit_transform(users_df[['age']])
        
        all_genres = set()
        users_df['preferred_genres'].apply(lambda x: all_genres.update([g.strip() for g in x.split(',')]))
        
        genre_list = sorted(list(all_genres))
        genre_to_idx = {g: i for i, g in enumerate(genre_list)}
        
        genre_features = np.zeros((num_users, len(genre_list)))
        
        for _, row in users_df.iterrows():
            user_idx = self.user_id_to_idx[row['user_id']]
            genres = [g.strip() for g in row['preferred_genres'].split(',')]
            for genre in genres:
                if genre in genre_to_idx:
                    genre_features[user_idx, genre_to_idx[genre]] = 1
        
        user_features = np.hstack([
            users_df['gender_encoded'].values.reshape(-1, 1),
            users_df['age_normalized'].values.reshape(-1, 1),
            genre_features
        ])
        
        self.user_features = user_features
        print(f'  用户特征维度: {user_features.shape}')
    
    def _process_ratings(self, ratings_df):
        print('  处理评分矩阵...')
        
        num_users = len(self.user_id_to_idx)
        num_movies = len(self.movie_id_to_idx)
        
        user_movie_matrix = np.zeros((num_users, num_movies))
        
        for _, row in ratings_df.iterrows():
            user_idx = self.user_id_to_idx.get(row['user_id'])
            movie_idx = self.movie_id_to_idx.get(row['movie_id'])
            
            if user_idx is not None and movie_idx is not None:
                user_movie_matrix[user_idx, movie_idx] = row['rating']
        
        self.user_movie_matrix = user_movie_matrix
        
        sparsity = 1.0 - np.count_nonzero(user_movie_matrix) / (num_users * num_movies)
        print(f'  矩阵稀疏度: {sparsity:.2%}')
        print(f'  已评分数量: {np.count_nonzero(user_movie_matrix)}')
    
    def get_user_rated_movies(self, user_id, ratings_df, movies_df):
        user_ratings = ratings_df[ratings_df['user_id'] == user_id]
        user_rated = user_ratings.merge(movies_df, on='movie_id', how='left')
        return user_rated[['movie_id', 'title', 'genre', 'rating', 'tags']]


def main():
    from data_generator import load_data
    
    print('测试数据预处理...')
    
    try:
        movies_df, users_df, ratings_df = load_data()
        print('数据加载成功!')
    except FileNotFoundError:
        print('数据文件不存在，先生成数据...')
        from data_generator import generate_movies, generate_users, generate_ratings, save_data
        movies_df = generate_movies()
        users_df = generate_users()
        ratings_df = generate_ratings(movies_df, users_df)
        save_data(movies_df, users_df, ratings_df)
    
    preprocessor = DataPreprocessor()
    data = preprocessor.load_and_preprocess(movies_df, users_df, ratings_df)
    
    print('\n预处理完成!')
    print(f'用户-电影矩阵维度: {data["user_movie_matrix"].shape}')
    print(f'电影特征维度: {data["movie_features"].shape}')
    print(f'用户特征维度: {data["user_features"].shape}')
    
    print('\n检查稀疏矩阵:')
    print(f'非零元素数量: {np.count_nonzero(data["user_movie_matrix"])}')
    print(f'稀疏度: {1.0 - np.count_nonzero(data["user_movie_matrix"]) / data["user_movie_matrix"].size:.2%}')


if __name__ == '__main__':
    main()

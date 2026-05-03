import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


class HybridRecommender:
    def __init__(self, n_neighbors=10, global_mean=3.5):
        self.n_neighbors = n_neighbors
        self.global_mean = global_mean
        
        self.user_movie_matrix = None
        self.movie_features = None
        self.user_features = None
        
        self.movie_id_to_idx = {}
        self.user_id_to_idx = {}
        self.idx_to_movie_id = {}
        self.idx_to_user_id = {}
        
        self.user_similarity = None
        self.movie_similarity = None
        self.content_movie_similarity = None
        
        self.user_mean_ratings = None
        self.movie_mean_ratings = None
        
        self.user_rated_count = None
        self.movie_rated_count = None
        
        self.is_trained = False
        
    def fit(self, data):
        print('正在训练推荐模型...')
        
        self.user_movie_matrix = data['user_movie_matrix']
        self.movie_features = data['movie_features']
        self.user_features = data['user_features']
        self.movie_id_to_idx = data['movie_id_to_idx']
        self.user_id_to_idx = data['user_id_to_idx']
        self.idx_to_movie_id = data['idx_to_movie_id']
        self.idx_to_user_id = data['idx_to_user_id']
        
        self._compute_statistics()
        
        print('  计算用户相似度...')
        self._compute_user_similarity()
        
        print('  计算电影相似度...')
        self._compute_movie_similarity()
        
        print('  构建最近邻索引...')
        self._build_nearest_neighbors()
        
        self.is_trained = True
        print('模型训练完成!')
        
        return self
    
    def _compute_statistics(self):
        matrix = self.user_movie_matrix.astype(float)
        matrix[matrix == 0] = np.nan
        
        self.user_mean_ratings = np.nanmean(matrix, axis=1)
        self.user_mean_ratings = np.nan_to_num(self.user_mean_ratings, nan=self.global_mean)
        
        self.movie_mean_ratings = np.nanmean(matrix, axis=0)
        self.movie_mean_ratings = np.nan_to_num(self.movie_mean_ratings, nan=self.global_mean)
        
        self.user_rated_count = np.sum(~np.isnan(matrix), axis=1)
        self.movie_rated_count = np.sum(~np.isnan(matrix), axis=0)
        
        rated_mask = ~np.isnan(matrix)
        if np.any(rated_mask):
            self.global_mean = np.nanmean(matrix)
        else:
            self.global_mean = 3.5
        
        print(f'    全局平均评分: {self.global_mean:.2f}')
        print(f'    用户平均评分范围: {self.user_mean_ratings.min():.2f} - {self.user_mean_ratings.max():.2f}')
    
    def _compute_user_similarity(self):
        matrix = self.user_movie_matrix.astype(float)
        matrix[matrix == 0] = np.nan
        
        user_mean = np.nanmean(matrix, axis=1, keepdims=True)
        user_mean = np.nan_to_num(user_mean, nan=self.global_mean)
        
        user_normalized = matrix - user_mean
        user_normalized = np.nan_to_num(user_normalized)
        
        self.user_similarity = cosine_similarity(user_normalized)
        np.fill_diagonal(self.user_similarity, 0)
        
        print(f'    用户相似度矩阵维度: {self.user_similarity.shape}')
    
    def _compute_movie_similarity(self):
        self.content_movie_similarity = cosine_similarity(self.movie_features)
        
        matrix = self.user_movie_matrix.T.astype(float)
        matrix[matrix == 0] = np.nan
        
        movie_mean = np.nanmean(matrix, axis=1, keepdims=True)
        movie_mean = np.nan_to_num(movie_mean, nan=self.global_mean)
        
        movie_normalized = matrix - movie_mean
        movie_normalized = np.nan_to_num(movie_normalized)
        
        rating_similarity = cosine_similarity(movie_normalized)
        
        self.movie_similarity = 0.7 * self.content_movie_similarity + 0.3 * rating_similarity
        np.fill_diagonal(self.movie_similarity, 0)
        
        print(f'    电影相似度矩阵维度: {self.movie_similarity.shape}')
    
    def _build_nearest_neighbors(self):
        pass
    
    def predict_rating(self, user_id, movie_id):
        if not self.is_trained:
            raise ValueError('模型尚未训练!')
        
        user_idx = self.user_id_to_idx.get(user_id)
        movie_idx = self.movie_id_to_idx.get(movie_id)
        
        if user_idx is None or movie_idx is None:
            return self.global_mean
        
        user_rated_count = self.user_rated_count[user_idx]
        movie_rated_count = self.movie_rated_count[movie_idx]
        
        if user_rated_count == 0:
            return self._predict_cold_start(user_idx, movie_idx, 'user')
        
        if movie_rated_count == 0:
            return self._predict_cold_start(user_idx, movie_idx, 'movie')
        
        cf_rating = self._predict_collaborative_filtering(user_idx, movie_idx)
        cb_rating = self._predict_content_based(user_idx, movie_idx)
        
        cf_valid = not (np.isnan(cf_rating) or np.isinf(cf_rating))
        cb_valid = not (np.isnan(cb_rating) or np.isinf(cb_rating))
        
        if not cf_valid and not cb_valid:
            return self._predict_baseline(user_idx, movie_idx)
        elif not cf_valid:
            final_rating = cb_rating
        elif not cb_valid:
            final_rating = cf_rating
        else:
            cf_weight = min(1.0, movie_rated_count / 10.0)
            cb_weight = 1.0 - cf_weight * 0.5
            total_weight = cf_weight + cb_weight
            final_rating = (cf_rating * cf_weight + cb_rating * cb_weight) / total_weight
        
        final_rating = np.clip(final_rating, 1.0, 5.0)
        
        return final_rating
    
    def _predict_collaborative_filtering(self, user_idx, movie_idx):
        user_ratings = self.user_movie_matrix[:, movie_idx]
        
        rated_users_mask = user_ratings > 0
        rated_count = np.sum(rated_users_mask)
        
        if rated_count == 0:
            return np.nan
        
        similarities = self.user_similarity[user_idx, rated_users_mask]
        other_ratings = user_ratings[rated_users_mask]
        
        other_user_indices = np.where(rated_users_mask)[0]
        other_means = self.user_mean_ratings[other_user_indices]
        
        abs_similarities = np.abs(similarities)
        if np.sum(abs_similarities) < 1e-8:
            return np.nan
        
        top_k = min(self.n_neighbors, len(similarities))
        top_indices = np.argsort(abs_similarities)[-top_k:]
        
        top_similarities = similarities[top_indices]
        top_ratings = other_ratings[top_indices]
        top_means = other_means[top_indices]
        top_abs = abs_similarities[top_indices]
        
        if np.sum(top_abs) < 1e-8:
            return np.nan
        
        deviations = top_ratings - top_means
        
        weighted_deviation = np.sum(top_similarities * deviations)
        weight_sum = np.sum(top_abs)
        
        prediction = self.user_mean_ratings[user_idx] + (weighted_deviation / weight_sum)
        
        return prediction
    
    def _predict_content_based(self, user_idx, movie_idx):
        user_rated_mask = self.user_movie_matrix[user_idx, :] > 0
        user_rated_count = np.sum(user_rated_mask)
        
        if user_rated_count == 0:
            return self.user_mean_ratings[user_idx]
        
        similarities = self.movie_similarity[movie_idx, user_rated_mask]
        user_ratings = self.user_movie_matrix[user_idx, user_rated_mask]
        
        abs_similarities = np.abs(similarities)
        if np.sum(abs_similarities) < 1e-8:
            return self.user_mean_ratings[user_idx]
        
        top_k = min(self.n_neighbors, len(similarities))
        top_indices = np.argsort(abs_similarities)[-top_k:]
        
        top_similarities = similarities[top_indices]
        top_ratings = user_ratings[top_indices]
        top_abs = abs_similarities[top_indices]
        
        if np.sum(top_abs) < 1e-8:
            return self.user_mean_ratings[user_idx]
        
        weighted_sum = np.sum(top_similarities * top_ratings)
        weight_sum = np.sum(top_abs)
        
        prediction = weighted_sum / weight_sum
        
        return prediction
    
    def _predict_baseline(self, user_idx, movie_idx):
        user_mean = self.user_mean_ratings[user_idx]
        movie_mean = self.movie_mean_ratings[movie_idx]
        
        prediction = 0.5 * user_mean + 0.3 * movie_mean + 0.2 * self.global_mean
        
        return np.clip(prediction, 1.0, 5.0)
    
    def _predict_cold_start(self, user_idx, movie_idx, cold_type):
        if cold_type == 'user':
            movie_mean = self.movie_mean_ratings[movie_idx]
            return np.clip(movie_mean, 1.0, 5.0)
        elif cold_type == 'movie':
            user_mean = self.user_mean_ratings[user_idx]
            return np.clip(user_mean, 1.0, 5.0)
        else:
            return self.global_mean
    
    def recommend_for_user(self, user_id, n_recommendations=10, exclude_rated=True):
        if not self.is_trained:
            raise ValueError('模型尚未训练!')
        
        user_idx = self.user_id_to_idx.get(user_id)
        if user_idx is None:
            print(f'用户 {user_id} 不存在，使用流行度推荐...')
            return self._recommend_by_popularity(n_recommendations)
        
        user_rated_count = self.user_rated_count[user_idx]
        
        if user_rated_count == 0:
            print(f'用户 {user_id} 是冷启动用户，使用混合策略推荐...')
            return self._recommend_for_cold_start(user_idx, n_recommendations)
        
        predictions = []
        
        for movie_id, movie_idx in self.movie_id_to_idx.items():
            if exclude_rated and self.user_movie_matrix[user_idx, movie_idx] > 0:
                continue
            
            predicted_rating = self.predict_rating(user_id, movie_id)
            predictions.append((movie_id, predicted_rating))
        
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:n_recommendations]
    
    def _recommend_by_popularity(self, n_recommendations):
        movie_scores = []
        
        for movie_id, movie_idx in self.movie_id_to_idx.items():
            score = self.movie_mean_ratings[movie_idx] + 0.01 * self.movie_rated_count[movie_idx]
            movie_scores.append((movie_id, score))
        
        movie_scores.sort(key=lambda x: x[1], reverse=True)
        
        return movie_scores[:n_recommendations]
    
    def _recommend_for_cold_start(self, user_idx, n_recommendations):
        movie_scores = []
        
        for movie_id, movie_idx in self.movie_id_to_idx.items():
            if self.user_movie_matrix[user_idx, movie_idx] > 0:
                continue
            
            content_score = self.movie_mean_ratings[movie_idx]
            popularity_bonus = min(0.5, self.movie_rated_count[movie_idx] * 0.005)
            
            final_score = content_score + popularity_bonus
            movie_scores.append((movie_id, final_score))
        
        movie_scores.sort(key=lambda x: x[1], reverse=True)
        
        return movie_scores[:n_recommendations]
    
    def get_similar_users(self, user_id, n=5):
        user_idx = self.user_id_to_idx.get(user_id)
        if user_idx is None:
            return []
        
        similarities = self.user_similarity[user_idx]
        similar_indices = np.argsort(similarities)[::-1]
        
        similar_users = []
        for idx in similar_indices:
            if similarities[idx] > 0 and len(similar_users) < n:
                similar_users.append({
                    'user_id': self.idx_to_user_id[idx],
                    'similarity': similarities[idx]
                })
        
        return similar_users
    
    def get_similar_movies(self, movie_id, n=5):
        movie_idx = self.movie_id_to_idx.get(movie_id)
        if movie_idx is None:
            return []
        
        similarities = self.movie_similarity[movie_idx]
        similar_indices = np.argsort(similarities)[::-1]
        
        similar_movies = []
        for idx in similar_indices:
            if similarities[idx] > 0 and len(similar_movies) < n:
                similar_movies.append({
                    'movie_id': self.idx_to_movie_id[idx],
                    'similarity': similarities[idx]
                })
        
        return similar_movies
    
    def get_user_rated_movies(self, user_id):
        user_idx = self.user_id_to_idx.get(user_id)
        if user_idx is None:
            return []
        
        rated = []
        for movie_id, movie_idx in self.movie_id_to_idx.items():
            rating = self.user_movie_matrix[user_idx, movie_idx]
            if rating > 0:
                rated.append({
                    'movie_id': movie_id,
                    'rating': rating
                })
        
        return rated


def main():
    from data_generator import load_data
    from preprocessor import DataPreprocessor
    
    print('测试修复后的推荐模型...')
    
    try:
        movies_df, users_df, ratings_df = load_data()
    except FileNotFoundError:
        print('先生成数据...')
        from data_generator import generate_movies, generate_users, generate_ratings, save_data
        movies_df = generate_movies()
        users_df = generate_users()
        ratings_df = generate_ratings(movies_df, users_df)
        save_data(movies_df, users_df, ratings_df)
    
    np.random.seed(42)
    user_groups = ratings_df.groupby('user_id')
    train_list = []
    test_list = []
    
    for user_id, group in user_groups:
        vals = group.values.tolist()
        n_test = max(1, int(len(vals) * 0.2))
        np.random.shuffle(vals)
        test_list.extend(vals[:n_test])
        train_list.extend(vals[n_test:])
    
    train_df = pd.DataFrame(train_list, columns=ratings_df.columns)
    test_df = pd.DataFrame(test_list, columns=ratings_df.columns)
    
    print(f'\n数据划分: 训练集 {len(train_df)}, 测试集 {len(test_df)}')
    
    preprocessor = DataPreprocessor()
    data = preprocessor.load_and_preprocess(movies_df, users_df, train_df)
    
    model = HybridRecommender(n_neighbors=10)
    model.fit(data)
    
    print('\n--- 检查预测值 ---')
    actuals = []
    predictions = []
    
    for _, row in test_df.iterrows():
        pred = model.predict_rating(row['user_id'], row['movie_id'])
        actuals.append(row['rating'])
        predictions.append(pred)
    
    actuals = np.array(actuals)
    predictions = np.array(predictions)
    
    print(f'  实际评分范围: {actuals.min()} - {actuals.max()}, 均值: {actuals.mean():.2f}')
    print(f'  预测评分范围: {predictions.min():.2f} - {predictions.max():.2f}, 均值: {predictions.mean():.2f}')
    
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    mae = mean_absolute_error(actuals, predictions)
    
    baseline_3_rmse = np.sqrt(mean_squared_error(actuals, np.full(len(actuals), 3.0)))
    baseline_mean_rmse = np.sqrt(mean_squared_error(actuals, np.full(len(actuals), train_df['rating'].mean())))
    
    print(f'\n  RMSE: {rmse:.4f} (基线3分: {baseline_3_rmse:.4f}, 基线均值: {baseline_mean_rmse:.4f})')
    print(f'  MAE: {mae:.4f}')
    
    if rmse < baseline_mean_rmse:
        print(f'  ✅ 模型优于基线!')
    else:
        print(f'  ⚠️ 模型需要进一步优化')
    
    print(f'\n--- 为用户1生成推荐 ---')
    recommendations = model.recommend_for_user(1, n_recommendations=5)
    
    for movie_id, rating in recommendations:
        movie_info = movies_df[movies_df['movie_id'] == movie_id].iloc[0]
        print(f'  《{movie_info["title"]}》: 预测评分 {rating:.2f}')


import pandas as pd

if __name__ == '__main__':
    main()

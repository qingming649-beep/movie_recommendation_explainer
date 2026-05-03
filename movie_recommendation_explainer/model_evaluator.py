import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.metrics_history = []
        
    def split_data(self, ratings_df, test_size=0.2, random_state=None):
        if random_state is None:
            random_state = self.random_state
        
        np.random.seed(random_state)
        
        user_groups = ratings_df.groupby('user_id')
        
        train_ratings = []
        test_ratings = []
        
        for user_id, group in user_groups:
            ratings = group.values.tolist()
            n_test = max(1, int(len(ratings) * test_size))
            
            np.random.shuffle(ratings)
            
            test_ratings.extend(ratings[:n_test])
            train_ratings.extend(ratings[n_test:])
        
        columns = ratings_df.columns.tolist()
        train_df = pd.DataFrame(train_ratings, columns=columns)
        test_df = pd.DataFrame(test_ratings, columns=columns)
        
        print(f'数据划分完成:')
        print(f'  训练集: {len(train_df)} 条评分')
        print(f'  测试集: {len(test_df)} 条评分')
        
        return train_df, test_df
    
    def create_user_movie_matrix(self, ratings_df, user_id_to_idx, movie_id_to_idx):
        num_users = len(user_id_to_idx)
        num_movies = len(movie_id_to_idx)
        
        matrix = np.zeros((num_users, num_movies))
        
        for _, row in ratings_df.iterrows():
            user_idx = user_id_to_idx.get(row['user_id'])
            movie_idx = movie_id_to_idx.get(row['movie_id'])
            
            if user_idx is not None and movie_idx is not None:
                matrix[user_idx, movie_idx] = row['rating']
        
        return matrix
    
    def evaluate_rating_prediction(self, model, test_ratings, movies_df, users_df):
        print('评估评分预测性能...')
        
        actual_ratings = []
        predicted_ratings = []
        
        for _, row in test_ratings.iterrows():
            user_id = row['user_id']
            movie_id = row['movie_id']
            actual = row['rating']
            
            predicted = model.predict_rating(user_id, movie_id)
            
            actual_ratings.append(actual)
            predicted_ratings.append(predicted)
        
        actual_ratings = np.array(actual_ratings)
        predicted_ratings = np.array(predicted_ratings)
        
        rmse = np.sqrt(mean_squared_error(actual_ratings, predicted_ratings))
        mae = mean_absolute_error(actual_ratings, predicted_ratings)
        
        n = len(actual_ratings)
        baseline_rmse = np.sqrt(np.mean((actual_ratings - 3.0) ** 2))
        baseline_mae = mean_absolute_error(actual_ratings, np.full(n, 3.0))
        
        print(f'\n评分预测评估结果:')
        print(f'  RMSE: {rmse:.4f} (基线: {baseline_rmse:.4f})')
        print(f'  MAE: {mae:.4f} (基线: {baseline_mae:.4f})')
        print(f'  预测样本数: {n}')
        
        return {
            'rmse': rmse,
            'mae': mae,
            'baseline_rmse': baseline_rmse,
            'baseline_mae': baseline_mae,
            'n_samples': n,
            'actual': actual_ratings,
            'predicted': predicted_ratings
        }
    
    def evaluate_recommendation_quality(self, model, test_ratings, movies_df, 
                                         users_df, ratings_df, k_values=[5, 10, 20]):
        print('\n评估推荐质量 (Precision@K, Recall@K)...')
        
        user_test_items = {}
        for _, row in test_ratings.iterrows():
            user_id = row['user_id']
            movie_id = row['movie_id']
            rating = row['rating']
            
            if rating >= 4:
                if user_id not in user_test_items:
                    user_test_items[user_id] = set()
                user_test_items[user_id].add(movie_id)
        
        valid_users = [uid for uid, items in user_test_items.items() if len(items) > 0]
        print(f'  有效测试用户数: {len(valid_users)}')
        
        results = {}
        
        for k in k_values:
            precisions = []
            recalls = []
            ndcgs = []
            
            for user_id in valid_users:
                recommendations = model.recommend_for_user(
                    user_id, n_recommendations=k, exclude_rated=True
                )
                recommended_movie_ids = [mid for mid, _ in recommendations]
                
                relevant_items = user_test_items[user_id]
                
                hits = len(set(recommended_movie_ids) & relevant_items)
                
                precision = hits / k if k > 0 else 0
                recall = hits / len(relevant_items) if len(relevant_items) > 0 else 0
                
                precisions.append(precision)
                recalls.append(recall)
                
                ndcg = self._compute_ndcg(recommended_movie_ids, relevant_items)
                ndcgs.append(ndcg)
            
            avg_precision = np.mean(precisions)
            avg_recall = np.mean(recalls)
            avg_ndcg = np.mean(ndcgs)
            
            f1_score = 2 * avg_precision * avg_recall / (avg_precision + avg_recall + 1e-10)
            
            results[k] = {
                'precision': avg_precision,
                'recall': avg_recall,
                'f1': f1_score,
                'ndcg': avg_ndcg
            }
            
            print(f'\n  @{k}:')
            print(f'    Precision: {avg_precision:.4f}')
            print(f'    Recall: {avg_recall:.4f}')
            print(f'    F1-Score: {f1_score:.4f}')
            print(f'    NDCG: {avg_ndcg:.4f}')
        
        return results
    
    def _compute_ndcg(self, recommended_items, relevant_items, k=None):
        if k is None:
            k = len(recommended_items)
        
        dcg = 0.0
        for i, item in enumerate(recommended_items[:k]):
            if item in relevant_items:
                dcg += 1.0 / np.log2(i + 2)
        
        n_rel = min(len(relevant_items), k)
        idcg = sum([1.0 / np.log2(i + 2) for i in range(n_rel)])
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def cross_validate(self, model_class, ratings_df, movies_df, users_df,
                       preprocessor, n_splits=5, random_state=None):
        print(f'\n开始 {n_splits}-折交叉验证...')
        
        if random_state is None:
            random_state = self.random_state
        
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        
        fold_metrics = []
        
        for fold, (train_idx, test_idx) in enumerate(kf.split(ratings_df), 1):
            print(f'\n  === 第 {fold} 折 ===')
            
            train_df = ratings_df.iloc[train_idx].copy()
            test_df = ratings_df.iloc[test_idx].copy()
            
            user_id_to_idx = preprocessor.user_id_to_idx
            movie_id_to_idx = preprocessor.movie_id_to_idx
            
            train_matrix = self.create_user_movie_matrix(
                train_df, user_id_to_idx, movie_id_to_idx
            )
            
            fold_data = {
                'user_movie_matrix': train_matrix,
                'movie_features': preprocessor.movie_features,
                'user_features': preprocessor.user_features,
                'movie_id_to_idx': movie_id_to_idx,
                'user_id_to_idx': user_id_to_idx,
                'idx_to_movie_id': preprocessor.idx_to_movie_id,
                'idx_to_user_id': preprocessor.idx_to_user_id
            }
            
            model = model_class(n_neighbors=10)
            model.fit(fold_data)
            
            eval_results = self.evaluate_rating_prediction(model, test_df, movies_df, users_df)
            
            fold_metrics.append({
                'fold': fold,
                'rmse': eval_results['rmse'],
                'mae': eval_results['mae']
            })
        
        print('\n' + '='*50)
        print('交叉验证结果汇总:')
        print('='*50)
        
        rmse_values = [m['rmse'] for m in fold_metrics]
        mae_values = [m['mae'] for m in fold_metrics]
        
        print(f'\nRMSE:')
        print(f'  平均值: {np.mean(rmse_values):.4f}')
        print(f'  标准差: {np.std(rmse_values):.4f}')
        print(f'  各折: {", ".join([f"{v:.4f}" for v in rmse_values])}')
        
        print(f'\nMAE:')
        print(f'  平均值: {np.mean(mae_values):.4f}')
        print(f'  标准差: {np.std(mae_values):.4f}')
        print(f'  各折: {", ".join([f"{v:.4f}" for v in mae_values])}')
        
        return {
            'fold_metrics': fold_metrics,
            'avg_rmse': np.mean(rmse_values),
            'std_rmse': np.std(rmse_values),
            'avg_mae': np.mean(mae_values),
            'std_mae': np.std(mae_values)
        }
    
    def compare_with_baseline(self, model, test_ratings):
        print('\n与基线模型比较...')
        
        actual = test_ratings['rating'].values
        n = len(actual)
        
        predicted_model = []
        for _, row in test_ratings.iterrows():
            pred = model.predict_rating(row['user_id'], row['movie_id'])
            predicted_model.append(pred)
        predicted_model = np.array(predicted_model)
        
        predicted_random = np.random.uniform(1, 5, n)
        predicted_mean = np.full(n, np.mean(actual))
        
        def compute_metrics(y_true, y_pred):
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            return {'rmse': rmse, 'mae': mae}
        
        metrics_model = compute_metrics(actual, predicted_model)
        metrics_random = compute_metrics(actual, predicted_random)
        metrics_mean = compute_metrics(actual, predicted_mean)
        
        print(f'\n{"="*60}')
        print(f'{"模型比较":^60}')
        print(f'{"="*60}')
        print(f'{"模型":<20} {"RMSE":<15} {"MAE":<15}')
        print(f'-'*60)
        print(f'{"混合推荐模型":<20} {metrics_model["rmse"]:<15.4f} {metrics_model["mae"]:<15.4f}')
        print(f'{"随机预测":<20} {metrics_random["rmse"]:<15.4f} {metrics_random["mae"]:<15.4f}')
        print(f'{"均值预测":<20} {metrics_mean["rmse"]:<15.4f} {metrics_mean["mae"]:<15.4f}')
        print(f'{"="*60}')
        
        improvement_over_random = (metrics_random['rmse'] - metrics_model['rmse']) / metrics_random['rmse'] * 100
        improvement_over_mean = (metrics_mean['rmse'] - metrics_model['rmse']) / metrics_mean['rmse'] * 100
        
        print(f'\n模型提升:')
        print(f'  相比随机预测: RMSE 降低 {improvement_over_random:.2f}%')
        print(f'  相比均值预测: RMSE 降低 {improvement_over_mean:.2f}%')
        
        return {
            'model': metrics_model,
            'random': metrics_random,
            'mean': metrics_mean
        }


def main():
    from data_generator import load_data
    from preprocessor import DataPreprocessor
    from recommendation_model import HybridRecommender
    
    print('测试模型评估器...')
    
    try:
        movies_df, users_df, ratings_df = load_data()
    except FileNotFoundError:
        print('先生成数据...')
        from data_generator import generate_movies, generate_users, generate_ratings, save_data
        movies_df = generate_movies()
        users_df = generate_users()
        ratings_df = generate_ratings(movies_df, users_df)
        save_data(movies_df, users_df, ratings_df)
    
    preprocessor = DataPreprocessor()
    data = preprocessor.load_and_preprocess(movies_df, users_df, ratings_df)
    
    evaluator = ModelEvaluator(random_state=42)
    
    train_df, test_df = evaluator.split_data(ratings_df, test_size=0.2)
    
    train_matrix = evaluator.create_user_movie_matrix(
        train_df, preprocessor.user_id_to_idx, preprocessor.movie_id_to_idx
    )
    
    train_data = {
        'user_movie_matrix': train_matrix,
        'movie_features': preprocessor.movie_features,
        'user_features': preprocessor.user_features,
        'movie_id_to_idx': preprocessor.movie_id_to_idx,
        'user_id_to_idx': preprocessor.user_id_to_idx,
        'idx_to_movie_id': preprocessor.idx_to_movie_id,
        'idx_to_user_id': preprocessor.idx_to_user_id
    }
    
    model = HybridRecommender(n_neighbors=10)
    model.fit(train_data)
    
    evaluator.evaluate_rating_prediction(model, test_df, movies_df, users_df)
    
    evaluator.evaluate_recommendation_quality(
        model, test_df, movies_df, users_df, ratings_df, k_values=[5, 10]
    )
    
    evaluator.compare_with_baseline(model, test_df)
    
    print('\n执行5折交叉验证...')
    evaluator.cross_validate(
        HybridRecommender, ratings_df, movies_df, users_df,
        preprocessor, n_splits=5
    )


if __name__ == '__main__':
    main()

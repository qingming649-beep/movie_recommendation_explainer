import numpy as np
import pandas as pd
from data_generator import load_data, generate_movies, generate_users, generate_ratings, save_data
from preprocessor import DataPreprocessor
from recommendation_model import HybridRecommender
from recommendation_explainer import RecommendationExplainer


def check_predictions():
    print("=" * 70)
    print("🔍 检查预测逻辑")
    print("=" * 70)
    
    try:
        movies_df, users_df, ratings_df = load_data()
    except FileNotFoundError:
        print("生成新数据...")
        movies_df = generate_movies()
        users_df = generate_users()
        ratings_df = generate_ratings(movies_df, users_df)
        save_data(movies_df, users_df, ratings_df)
    
    print(f"\n数据统计:")
    print(f"  电影: {len(movies_df)}")
    print(f"  用户: {len(users_df)}")
    print(f"  评分: {len(ratings_df)}")
    
    print("\n--- 检查1: 查看评分分布 ---")
    rating_counts = ratings_df['rating'].value_counts().sort_index()
    print("  评分分布:")
    for rating, count in rating_counts.items():
        print(f"    {rating} 分: {count} 条 ({count/len(ratings_df)*100:.1f}%)")
    
    print("\n--- 检查2: 简单的训练/测试划分 ---")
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
    
    print(f"  训练集: {len(train_df)} 条")
    print(f"  测试集: {len(test_df)} 条")
    
    print("\n--- 检查3: 分别测试协同过滤和内容过滤 ---")
    
    preprocessor = DataPreprocessor()
    data = preprocessor.load_and_preprocess(movies_df, users_df, train_df)
    
    model = HybridRecommender(n_neighbors=10)
    model.fit(data)
    
    all_cf = []
    all_cb = []
    all_final = []
    all_actual = []
    cold_start_count = 0
    
    print("\n  逐个预测测试样本...")
    
    for idx, row in test_df.iterrows():
        user_id = row['user_id']
        movie_id = row['movie_id']
        actual = row['rating']
        
        user_idx = model.user_id_to_idx.get(user_id)
        movie_idx = model.movie_id_to_idx.get(movie_id)
        
        if user_idx is None or movie_idx is None:
            continue
        
        user_rated_count = np.sum(model.user_movie_matrix[user_idx, :] > 0)
        if user_rated_count == 0:
            cold_start_count += 1
        
        cf_rating = model._predict_collaborative_filtering(user_idx, movie_idx)
        cb_rating = model._predict_content_based(user_idx, movie_idx)
        
        if np.isnan(cf_rating):
            final = cb_rating
        elif np.isnan(cb_rating):
            final = cf_rating
        else:
            final = 0.5 * cf_rating + 0.5 * cb_rating
        
        final = np.clip(final, 1.0, 5.0)
        
        all_actual.append(actual)
        all_final.append(final)
        all_cf.append(cf_rating if not np.isnan(cf_rating) else np.nan)
        all_cb.append(cb_rating if not np.isnan(cb_rating) else np.nan)
    
    all_actual = np.array(all_actual)
    all_final = np.array(all_final)
    all_cf = np.array(all_cf)
    all_cb = np.array(all_cb)
    
    print(f"\n  冷启动用户（训练集中无评分）的测试样本数: {cold_start_count}")
    print(f"\n  预测值统计:")
    print(f"    实际评分范围: {all_actual.min()} - {all_actual.max()}")
    print(f"    预测评分范围: {all_final.min():.2f} - {all_final.max():.2f}")
    print(f"    实际评分均值: {all_actual.mean():.2f}")
    print(f"    预测评分均值: {all_final.mean():.2f}")
    
    cf_valid = ~np.isnan(all_cf)
    cb_valid = ~np.isnan(all_cb)
    
    print(f"\n    CF有效预测数: {np.sum(cf_valid)} / {len(all_cf)}")
    print(f"    CB有效预测数: {np.sum(cb_valid)} / {len(all_cb)}")
    
    if np.sum(cf_valid) > 0:
        print(f"    CF预测范围: {np.nanmin(all_cf):.2f} - {np.nanmax(all_cf):.2f}")
    if np.sum(cb_valid) > 0:
        print(f"    CB预测范围: {np.nanmin(all_cb):.2f} - {np.nanmax(all_cb):.2f}")
    
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    
    final_rmse = np.sqrt(mean_squared_error(all_actual, all_final))
    final_mae = mean_absolute_error(all_actual, all_final)
    
    baseline_3_rmse = np.sqrt(mean_squared_error(all_actual, np.full(len(all_actual), 3.0)))
    baseline_3_mae = mean_absolute_error(all_actual, np.full(len(all_actual), 3.0))
    
    mean_rating = train_df['rating'].mean()
    baseline_mean_rmse = np.sqrt(mean_squared_error(all_actual, np.full(len(all_actual), mean_rating)))
    baseline_mean_mae = mean_absolute_error(all_actual, np.full(len(all_actual), mean_rating))
    
    print(f"\n  评估结果:")
    print(f"    混合模型 RMSE: {final_rmse:.4f}")
    print(f"    混合模型 MAE: {final_mae:.4f}")
    print(f"    基线(预测3分) RMSE: {baseline_3_rmse:.4f}")
    print(f"    基线(预测3分) MAE: {baseline_3_mae:.4f}")
    print(f"    训练集均值({mean_rating:.2f}) RMSE: {baseline_mean_rmse:.4f}")
    print(f"    训练集均值({mean_rating:.2f}) MAE: {baseline_mean_mae:.4f}")
    
    print("\n--- 检查4: 分析预测误差来源 ---")
    
    errors = np.abs(all_final - all_actual)
    
    error_by_rating = {}
    for actual, error in zip(all_actual, errors):
        if actual not in error_by_rating:
            error_by_rating[actual] = []
        error_by_rating[actual].append(error)
    
    print("\n  按实际评分的误差分布:")
    for rating in sorted(error_by_rating.keys()):
        avg_err = np.mean(error_by_rating[rating])
        count = len(error_by_rating[rating])
        print(f"    实际 {int(rating)} 分 (n={count}): 平均误差 {avg_err:.2f}")
    
    print("\n--- 检查5: 推荐是否排除已评分电影 ---")
    
    test_user_id = 1
    user_rated_in_train = set(train_df[train_df['user_id'] == test_user_id]['movie_id'])
    user_rated_in_test = set(test_df[test_df['user_id'] == test_user_id]['movie_id'])
    
    print(f"\n  用户 {test_user_id}:")
    print(f"    训练集中已评分: {sorted(user_rated_in_train)}")
    print(f"    测试集中已评分: {sorted(user_rated_in_test)}")
    
    recommendations = model.recommend_for_user(test_user_id, n_recommendations=20, exclude_rated=True)
    recommended_movie_ids = [mid for mid, _ in recommendations]
    
    overlap_with_train = set(recommended_movie_ids) & user_rated_in_train
    overlap_with_test = set(recommended_movie_ids) & user_rated_in_test
    
    print(f"\n    推荐电影ID: {recommended_movie_ids[:10]}...")
    print(f"    与训练集重叠 (应该为空): {overlap_with_train}")
    print(f"    与测试集重叠: {overlap_with_test}")
    
    if len(overlap_with_train) > 0:
        print("    ❌ 警告: 推荐包含用户已评分的电影!")
    else:
        print("    ✅ 推荐正确排除了训练集中已评分的电影")
    
    print("\n--- 检查6: 冷启动用户测试 ---")
    
    class ColdStartUser:
        def __init__(self, user_id):
            self.user_id = user_id
            self.ratings = []
        
        def add_rating(self, movie_id, rating):
            self.ratings.append({'movie_id': movie_id, 'rating': rating})
    
    cold_user = ColdStartUser(user_id=99999)
    
    print(f"\n  模拟新用户 (ID={cold_user.user_id})，无任何评分...")
    print(f"  问题: 当前模型设计为基于现有用户ID工作，新用户需要特殊处理")
    
    print("\n  检查现有用户中评分最少的用户:")
    user_rating_counts = ratings_df.groupby('user_id').size()
    min_ratings = user_rating_counts.min()
    users_with_min = user_rating_counts[user_rating_counts == min_ratings].index.tolist()
    
    print(f"    最少评分数: {min_ratings}")
    print(f"    有 {len(users_with_min)} 个用户只有 {min_ratings} 个评分")
    
    if min_ratings <= 3:
        sample_user = users_with_min[0]
        print(f"\n  测试用户 {sample_user} (只有 {min_ratings} 个评分):")
        
        user_ratings = ratings_df[ratings_df['user_id'] == sample_user]
        print(f"    评分详情:")
        for _, r in user_ratings.iterrows():
            movie = movies_df[movies_df['movie_id'] == r['movie_id']].iloc[0]
            print(f"      • 《{movie['title']}》: {r['rating']} 分")
        
        recs = model.recommend_for_user(sample_user, n_recommendations=5)
        print(f"\n    推荐结果:")
        for mid, score in recs:
            movie = movies_df[movies_df['movie_id'] == mid].iloc[0]
            print(f"      • 《{movie['title']}》: 预测评分 {score:.2f}")
    
    print("\n" + "=" * 70)
    print("✅ 诊断完成")
    print("=" * 70)
    
    return {
        'movies_df': movies_df,
        'users_df': users_df,
        'ratings_df': ratings_df,
        'train_df': train_df,
        'test_df': test_df,
        'model': model,
        'preprocessor': preprocessor
    }


if __name__ == '__main__':
    check_predictions()

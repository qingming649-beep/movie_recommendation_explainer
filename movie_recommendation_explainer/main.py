import os
import sys


def check_dependencies():
    print("检查依赖...")
    required = ['pandas', 'numpy', 'sklearn']
    missing = []
    
    for package in required:
        try:
            if package == 'sklearn':
                import sklearn
            else:
                __import__(package)
            print(f"  ✓ {package} 已安装")
        except ImportError:
            missing.append(package)
            print(f"  ✗ {package} 未安装")
    
    if missing:
        print(f"\n缺少依赖: {', '.join(missing)}")
        print("请运行: pip install -r requirements.txt")
        return False
    
    return True


def print_header():
    print("\n" + "=" * 70)
    print("🎬 电影推荐解释器 🎬")
    print("=" * 70)
    print("一个基于混合推荐系统的电影推荐工具，支持可解释性推荐")
    print("-" * 70)


def print_menu():
    print("\n" + "=" * 70)
    print("主菜单")
    print("=" * 70)
    print("")
    print("  [1] 生成模拟数据")
    print("  [2] 训练推荐模型")
    print("  [3] 评估模型性能")
    print("  [4] 查看用户档案")
    print("  [5] 为用户生成推荐 (带解释)")
    print("  [6] 运行完整演示")
    print("  [0] 退出")
    print("")
    print("-" * 70)


def generate_data():
    print("\n" + "=" * 70)
    print("生成模拟数据")
    print("=" * 70)
    
    from data_generator import (
        generate_movies, generate_users, generate_ratings, save_data
    )
    
    print("\n正在生成电影数据...")
    movies_df = generate_movies()
    print(f"  ✓ 生成了 {len(movies_df)} 部电影")
    
    print("正在生成用户数据...")
    users_df = generate_users()
    print(f"  ✓ 生成了 {len(users_df)} 个用户")
    
    print("正在生成评分数据...")
    ratings_df = generate_ratings(movies_df, users_df, ratings_per_user=20)
    print(f"  ✓ 生成了 {len(ratings_df)} 条评分记录")
    
    print("\n正在保存数据...")
    save_data(movies_df, users_df, ratings_df)
    
    print("\n" + "=" * 70)
    print("数据生成完成!")
    print("=" * 70)
    
    return movies_df, users_df, ratings_df


def load_or_generate_data():
    data_files = ['movies.csv', 'users.csv', 'ratings.csv']
    all_exist = all(os.path.exists(f) for f in data_files)
    
    if all_exist:
        print("\n找到现有数据文件，是否加载?")
        choice = input("  [Y] 加载现有数据  [N] 重新生成  [默认: Y]: ").strip().upper()
        
        if choice != 'N':
            from data_generator import load_data
            print("\n正在加载数据...")
            movies_df, users_df, ratings_df = load_data()
            print(f"  ✓ 电影: {len(movies_df)} 部")
            print(f"  ✓ 用户: {len(users_df)} 个")
            print(f"  ✓ 评分: {len(ratings_df)} 条")
            return movies_df, users_df, ratings_df
    
    return generate_data()


def train_model(movies_df, users_df, ratings_df):
    print("\n" + "=" * 70)
    print("训练推荐模型")
    print("=" * 70)
    
    from preprocessor import DataPreprocessor
    from recommendation_model import HybridRecommender
    
    print("\n正在预处理数据...")
    preprocessor = DataPreprocessor()
    data = preprocessor.load_and_preprocess(movies_df, users_df, ratings_df)
    
    print("\n正在训练混合推荐模型...")
    model = HybridRecommender(n_neighbors=10)
    model.fit(data)
    
    print("\n" + "=" * 70)
    print("模型训练完成!")
    print("=" * 70)
    
    return model, preprocessor


def evaluate_model(model, preprocessor, movies_df, users_df, ratings_df):
    print("\n" + "=" * 70)
    print("评估模型性能")
    print("=" * 70)
    
    from model_evaluator import ModelEvaluator
    
    evaluator = ModelEvaluator(random_state=42)
    
    print("\n[1/4] 划分数据集...")
    train_df, test_df = evaluator.split_data(ratings_df, test_size=0.2)
    
    print("\n[2/4] 评估评分预测...")
    evaluator.evaluate_rating_prediction(model, test_df, movies_df, users_df)
    
    print("\n[3/4] 评估推荐质量...")
    evaluator.evaluate_recommendation_quality(
        model, test_df, movies_df, users_df, ratings_df, k_values=[5, 10]
    )
    
    print("\n[4/4] 与基线模型比较...")
    evaluator.compare_with_baseline(model, test_df)
    
    print("\n" + "=" * 70)
    print("模型评估完成!")
    print("=" * 70)


def show_user_profile(model, movies_df, users_df, ratings_df):
    print("\n" + "=" * 70)
    print("查看用户档案")
    print("=" * 70)
    
    from recommendation_explainer import RecommendationExplainer
    
    print(f"\n可用用户ID范围: 1 - {len(users_df)}")
    
    try:
        user_id = int(input("\n请输入用户ID: ").strip())
    except ValueError:
        print("无效的用户ID!")
        return
    
    if user_id < 1 or user_id > len(users_df):
        print(f"用户ID必须在 1 到 {len(users_df)} 之间!")
        return
    
    explainer = RecommendationExplainer(model, movies_df, users_df, ratings_df)
    print("\n" + explainer.show_user_profile(user_id))


def recommend_for_user(model, movies_df, users_df, ratings_df):
    print("\n" + "=" * 70)
    print("为用户生成推荐")
    print("=" * 70)
    
    from recommendation_explainer import RecommendationExplainer
    
    print(f"\n可用用户ID范围: 1 - {len(users_df)}")
    
    try:
        user_id = int(input("请输入用户ID: ").strip())
    except ValueError:
        print("无效的用户ID!")
        return
    
    if user_id < 1 or user_id > len(users_df):
        print(f"用户ID必须在 1 到 {len(users_df)} 之间!")
        return
    
    try:
        n_recs = int(input("推荐数量 [默认: 5]: ").strip() or "5")
    except ValueError:
        n_recs = 5
    
    print(f"\n正在为用户 {user_id} 生成 {n_recs} 个推荐...")
    
    recommendations = model.recommend_for_user(user_id, n_recommendations=n_recs)
    
    if not recommendations:
        print("没有生成任何推荐!")
        return
    
    explainer = RecommendationExplainer(model, movies_df, users_df, ratings_df)
    
    print(f"\n" + "=" * 70)
    print(f"🎬 为用户 {user_id} 的推荐结果")
    print("=" * 70)
    
    for i, (movie_id, predicted_rating) in enumerate(recommendations, 1):
        movie_info = movies_df[movies_df['movie_id'] == movie_id].iloc[0]
        
        print(f"\n{'='*70}")
        print(f"【推荐 #{i}】《{movie_info['title']}》")
        print(f"{'='*70}")
        print(f"   年份: {movie_info['year']}")
        print(f"   类型: {movie_info['genre']}")
        print(f"   导演: {movie_info['director']}")
        print(f"   标签: {movie_info['tags']}")
        print(f"   预测评分: {predicted_rating:.2f} / 5.0")
        
        explanation = explainer.explain_recommendation(user_id, movie_id, predicted_rating)
        print(f"\n   💡 推荐理由: {explanation['summary']}")
        
        if explanation['detailed_explanations']:
            print(f"\n   📊 详细分析:")
            for exp in explanation['detailed_explanations']:
                strength = int(round(exp['strength'] * 5))
                stars = "⭐" * strength + "☆" * (5 - strength)
                print(f"      • [{stars}] {exp['title']}: {exp['description']}")


def run_full_demo():
    print("\n" + "=" * 70)
    print("🎬 运行完整演示 🎬")
    print("=" * 70)
    
    movies_df, users_df, ratings_df = load_or_generate_data()
    
    model, preprocessor = train_model(movies_df, users_df, ratings_df)
    
    evaluate_model(model, preprocessor, movies_df, users_df, ratings_df)
    
    from recommendation_explainer import RecommendationExplainer
    
    test_user_id = 1
    
    print("\n" + "=" * 70)
    print("演示: 查看用户档案")
    print("=" * 70)
    
    explainer = RecommendationExplainer(model, movies_df, users_df, ratings_df)
    print(explainer.show_user_profile(test_user_id))
    
    print("\n" + "=" * 70)
    print("演示: 生成推荐及详细解释")
    print("=" * 70)
    
    recommendations = model.recommend_for_user(test_user_id, n_recommendations=3)
    
    for movie_id, predicted_rating in recommendations:
        explanation = explainer.explain_recommendation(test_user_id, movie_id, predicted_rating)
        formatted = explainer.format_explanation(explanation, show_details=True)
        print(formatted)
        print()
    
    print("\n" + "=" * 70)
    print("🎉 完整演示完成! 🎉")
    print("=" * 70)
    print("\n您可以通过主菜单进行更多操作。")


def main():
    print_header()
    
    if not check_dependencies():
        sys.exit(1)
    
    movies_df = users_df = ratings_df = None
    model = None
    preprocessor = None
    
    while True:
        print_menu()
        
        choice = input("\n请选择操作 [0-6]: ").strip()
        
        if choice == '0':
            print("\n感谢使用电影推荐解释器! 👋")
            break
        
        elif choice == '1':
            movies_df, users_df, ratings_df = generate_data()
            model = None
        
        elif choice == '2':
            if movies_df is None:
                movies_df, users_df, ratings_df = load_or_generate_data()
            model, preprocessor = train_model(movies_df, users_df, ratings_df)
        
        elif choice == '3':
            if model is None:
                print("\n请先训练模型 (选项 2)")
                continue
            evaluate_model(model, preprocessor, movies_df, users_df, ratings_df)
        
        elif choice == '4':
            if model is None:
                print("\n请先训练模型 (选项 2)")
                continue
            show_user_profile(model, movies_df, users_df, ratings_df)
        
        elif choice == '5':
            if model is None:
                print("\n请先训练模型 (选项 2)")
                continue
            recommend_for_user(model, movies_df, users_df, ratings_df)
        
        elif choice == '6':
            run_full_demo()
            movies_df, users_df, ratings_df = None, None, None
            model = None
        
        else:
            print("\n无效的选择，请重新输入。")
        
        if choice in ['1', '2', '3', '4', '5', '6']:
            input("\n按 Enter 键继续...")


if __name__ == '__main__':
    main()

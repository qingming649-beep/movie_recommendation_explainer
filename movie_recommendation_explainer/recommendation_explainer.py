import numpy as np
from collections import defaultdict, Counter


class RecommendationExplainer:
    def __init__(self, model, movies_df, users_df, ratings_df):
        self.model = model
        self.movies_df = movies_df
        self.users_df = users_df
        self.ratings_df = ratings_df
        
        self.movie_id_to_info = {}
        for _, row in movies_df.iterrows():
            self.movie_id_to_info[row['movie_id']] = {
                'title': row['title'],
                'genre': row['genre'],
                'director': row['director'],
                'year': row['year'],
                'tags': row['tags'] if pd.notna(row['tags']) else ''
            }
        
        self.user_id_to_info = {}
        for _, row in users_df.iterrows():
            self.user_id_to_info[row['user_id']] = {
                'name': row['name'],
                'age': row['age'],
                'gender': row['gender'],
                'preferred_genres': row['preferred_genres']
            }
        
        self.user_rated_movies = defaultdict(list)
        for _, row in ratings_df.iterrows():
            self.user_rated_movies[row['user_id']].append({
                'movie_id': row['movie_id'],
                'rating': row['rating']
            })
    
    def explain_recommendation(self, user_id, movie_id, predicted_rating, top_n_similar=3):
        movie_info = self.movie_id_to_info.get(movie_id, {})
        user_info = self.user_id_to_info.get(user_id, {})
        
        explanations = {
            'user_id': user_id,
            'user_name': user_info.get('name', '未知'),
            'movie_id': movie_id,
            'movie_title': movie_info.get('title', '未知电影'),
            'predicted_rating': round(predicted_rating, 2),
            'factors': [],
            'summary': '',
            'detailed_explanations': []
        }
        
        genre_explanation = self._explain_by_genre(user_id, movie_id)
        if genre_explanation:
            explanations['factors'].append('genre')
            explanations['detailed_explanations'].append(genre_explanation)
        
        similar_users_explanation = self._explain_by_similar_users(
            user_id, movie_id, top_n=top_n_similar
        )
        if similar_users_explanation:
            explanations['factors'].append('similar_users')
            explanations['detailed_explanations'].append(similar_users_explanation)
        
        history_explanation = self._explain_by_history(
            user_id, movie_id, top_n=top_n_similar
        )
        if history_explanation:
            explanations['factors'].append('history')
            explanations['detailed_explanations'].append(history_explanation)
        
        tag_explanation = self._explain_by_tags(user_id, movie_id)
        if tag_explanation:
            explanations['factors'].append('tags')
            explanations['detailed_explanations'].append(tag_explanation)
        
        director_explanation = self._explain_by_director(user_id, movie_id)
        if director_explanation:
            explanations['factors'].append('director')
            explanations['detailed_explanations'].append(director_explanation)
        
        explanations['summary'] = self._generate_summary(explanations, movie_info)
        
        return explanations
    
    def _explain_by_genre(self, user_id, movie_id):
        movie_info = self.movie_id_to_info.get(movie_id)
        if not movie_info:
            return None
        
        movie_genres = set(g.strip() for g in movie_info['genre'].split(','))
        
        user_rated = self.user_rated_movies.get(user_id, [])
        
        high_rated_same_genre = []
        for rated in user_rated:
            if rated['rating'] >= 4:
                rated_movie = self.movie_id_to_info.get(rated['movie_id'])
                if rated_movie:
                    rated_genres = set(g.strip() for g in rated_movie['genre'].split(','))
                    common_genres = movie_genres & rated_genres
                    if common_genres:
                        high_rated_same_genre.append({
                            'title': rated_movie['title'],
                            'rating': rated['rating'],
                            'common_genres': list(common_genres)
                        })
        
        if high_rated_same_genre:
            return {
                'type': 'genre',
                'title': '类型匹配',
                'description': f"这部电影属于 {', '.join(movie_genres)} 类型",
                'evidence': high_rated_same_genre[:3],
                'strength': len(high_rated_same_genre) * 0.33
            }
        
        user_info = self.user_id_to_info.get(user_id)
        if user_info:
            preferred_genres = set(g.strip() for g in user_info['preferred_genres'].split(','))
            common_preferred = movie_genres & preferred_genres
            if common_preferred:
                return {
                    'type': 'genre',
                    'title': '偏好类型',
                    'description': f"这是您偏好的 {', '.join(common_preferred)} 类型电影",
                    'evidence': [],
                    'strength': 0.5
                }
        
        return None
    
    def _explain_by_similar_users(self, user_id, movie_id, top_n=3):
        similar_users = self.model.get_similar_users(user_id, n=top_n * 2)
        
        users_who_liked = []
        for sim_user in similar_users:
            sim_user_id = sim_user['user_id']
            
            user_ratings = self.user_rated_movies.get(sim_user_id, [])
            for rated in user_ratings:
                if rated['movie_id'] == movie_id and rated['rating'] >= 4:
                    user_info = self.user_id_to_info.get(sim_user_id, {})
                    users_who_liked.append({
                        'user_id': sim_user_id,
                        'user_name': user_info.get('name', '未知'),
                        'rating': rated['rating'],
                        'similarity': sim_user['similarity']
                    })
                    break
        
        if users_who_liked:
            avg_similarity = np.mean([u['similarity'] for u in users_who_liked])
            
            return {
                'type': 'similar_users',
                'title': '相似用户喜爱',
                'description': f"有 {len(users_who_liked)} 位与您口味相似的用户喜欢这部电影",
                'evidence': users_who_liked[:top_n],
                'strength': min(1.0, len(users_who_liked) * 0.3 + avg_similarity * 0.4)
            }
        
        return None
    
    def _explain_by_history(self, user_id, movie_id, top_n=3):
        movie_info = self.movie_id_to_info.get(movie_id)
        if not movie_info:
            return None
        
        similar_movies = self.model.get_similar_movies(movie_id, n=top_n * 3)
        
        user_rated_high = {}
        for rated in self.user_rated_movies.get(user_id, []):
            if rated['rating'] >= 4:
                user_rated_high[rated['movie_id']] = rated['rating']
        
        similar_and_liked = []
        for sim_movie in similar_movies:
            sim_movie_id = sim_movie['movie_id']
            if sim_movie_id in user_rated_high:
                sim_movie_info = self.movie_id_to_info.get(sim_movie_id)
                if sim_movie_info:
                    similar_and_liked.append({
                        'title': sim_movie_info['title'],
                        'movie_id': sim_movie_id,
                        'your_rating': user_rated_high[sim_movie_id],
                        'similarity': sim_movie['similarity']
                    })
        
        if similar_and_liked:
            avg_similarity = np.mean([s['similarity'] for s in similar_and_liked])
            
            return {
                'type': 'history',
                'title': '与您喜欢的电影相似',
                'description': f"这部电影与您之前喜欢的 {len(similar_and_liked)} 部电影风格相似",
                'evidence': similar_and_liked[:top_n],
                'strength': min(1.0, len(similar_and_liked) * 0.25 + avg_similarity * 0.5)
            }
        
        return None
    
    def _explain_by_tags(self, user_id, movie_id):
        movie_info = self.movie_id_to_info.get(movie_id)
        if not movie_info or not movie_info['tags']:
            return None
        
        movie_tags = set(t.strip() for t in movie_info['tags'].split(',') if t.strip())
        
        user_tag_ratings = defaultdict(list)
        for rated in self.user_rated_movies.get(user_id, []):
            if rated['rating'] >= 4:
                rated_movie = self.movie_id_to_info.get(rated['movie_id'])
                if rated_movie and rated_movie['tags']:
                    for tag in rated_movie['tags'].split(','):
                        tag = tag.strip()
                        if tag:
                            user_tag_ratings[tag].append(rated['rating'])
        
        user_liked_tags = {
            tag: np.mean(ratings) 
            for tag, ratings in user_tag_ratings.items() 
            if len(ratings) >= 1
        }
        
        common_tags = movie_tags & set(user_liked_tags.keys())
        
        if common_tags:
            tag_details = []
            for tag in common_tags:
                tag_details.append({
                    'tag': tag,
                    'avg_rating_for_tag': round(user_liked_tags[tag], 2)
                })
            
            return {
                'type': 'tags',
                'title': '标签匹配',
                'description': f"这部电影有您喜欢的标签: {', '.join(common_tags)}",
                'evidence': tag_details,
                'strength': len(common_tags) * 0.25
            }
        
        return None
    
    def _explain_by_director(self, user_id, movie_id):
        movie_info = self.movie_id_to_info.get(movie_id)
        if not movie_info:
            return None
        
        movie_directors = set(d.strip() for d in movie_info['director'].split(','))
        
        user_director_ratings = defaultdict(list)
        for rated in self.user_rated_movies.get(user_id, []):
            if rated['rating'] >= 4:
                rated_movie = self.movie_id_to_info.get(rated['movie_id'])
                if rated_movie:
                    for director in rated_movie['director'].split(','):
                        director = director.strip()
                        user_director_ratings[director].append({
                            'title': rated_movie['title'],
                            'rating': rated['rating']
                        })
        
        common_directors = movie_directors & set(user_director_ratings.keys())
        
        if common_directors:
            director_details = []
            for director in common_directors:
                director_details.append({
                    'director': director,
                    'liked_movies': user_director_ratings[director]
                })
            
            total_liked = sum(len(d['liked_movies']) for d in director_details)
            
            return {
                'type': 'director',
                'title': '导演偏好',
                'description': f"您之前喜欢过 {', '.join(common_directors)} 的其他作品",
                'evidence': director_details,
                'strength': min(1.0, total_liked * 0.35)
            }
        
        return None
    
    def _generate_summary(self, explanations, movie_info):
        factors = explanations['factors']
        movie_title = movie_info.get('title', '这部电影')
        rating = explanations['predicted_rating']
        
        if not factors:
            return f"我们预测您会给 {movie_title} 打 {rating} 分（满分5分）。"
        
        factor_descriptions = {
            'genre': '类型匹配',
            'similar_users': '相似用户喜爱',
            'history': '与您历史喜好相似',
            'tags': '标签匹配',
            'director': '导演偏好'
        }
        
        active_factors = [factor_descriptions.get(f, f) for f in factors]
        
        if len(active_factors) == 1:
            reason = f"主要因为{active_factors[0]}"
        elif len(active_factors) == 2:
            reason = f"因为{active_factors[0]}和{active_factors[1]}"
        else:
            reason = f"因为{', '.join(active_factors[:-1])}，以及{active_factors[-1]}"
        
        summary = f"我们预测您会给《{movie_title}》打 {rating} 分（满分5分），{reason}。"
        
        return summary
    
    def format_explanation(self, explanation, show_details=True):
        lines = []
        
        lines.append("=" * 60)
        lines.append(f"🎬 推荐解释: {explanation['movie_title']}")
        lines.append("=" * 60)
        lines.append(f"")
        lines.append(f"👤 用户: {explanation['user_name']} (ID: {explanation['user_id']})")
        lines.append(f"⭐ 预测评分: {explanation['predicted_rating']} / 5.0")
        lines.append(f"")
        lines.append(f"📝 综合解释:")
        lines.append(f"   {explanation['summary']}")
        
        if show_details and explanation['detailed_explanations']:
            lines.append(f"")
            lines.append(f"📊 详细分析:")
            lines.append(f"-" * 60)
            
            for exp in explanation['detailed_explanations']:
                lines.append(f"")
                strength_stars = "⭐" * int(round(exp['strength'] * 5))
                lines.append(f"【{exp['title']}】 {strength_stars}")
                lines.append(f"   {exp['description']}")
                
                if exp['evidence']:
                    lines.append(f"   证据:")
                    for ev in exp['evidence']:
                        if 'title' in ev and 'rating' in ev:
                            lines.append(f"      • 《{ev['title']}》- 您评了 {ev['rating']} 分")
                        elif 'title' in ev and 'your_rating' in ev:
                            lines.append(f"      • 《{ev['title']}》- 您评了 {ev['your_rating']} 分 (相似度: {ev['similarity']:.2f})")
                        elif 'user_name' in ev:
                            lines.append(f"      • {ev['user_name']} (相似度: {ev['similarity']:.2f}) 评了 {ev['rating']} 分")
                        elif 'tag' in ev:
                            lines.append(f"      • \"{ev['tag']}\" - 您对这类标签电影的平均评分: {ev['avg_rating_for_tag']}")
                        elif 'director' in ev:
                            lines.append(f"      • {ev['director']}:")
                            for movie in ev.get('liked_movies', []):
                                lines.append(f"        - 《{movie['title']}》- 您评了 {movie['rating']} 分")
        
        lines.append(f"")
        lines.append("=" * 60)
        
        return "\n".join(lines)
    
    def explain_all_recommendations(self, user_id, recommendations, top_n_similar=3):
        all_explanations = []
        
        for movie_id, predicted_rating in recommendations:
            explanation = self.explain_recommendation(
                user_id, movie_id, predicted_rating, top_n_similar
            )
            all_explanations.append(explanation)
        
        return all_explanations
    
    def show_user_profile(self, user_id):
        user_info = self.user_id_to_info.get(user_id)
        if not user_info:
            return f"用户 {user_id} 不存在"
        
        user_rated = self.user_rated_movies.get(user_id, [])
        
        lines = []
        lines.append("=" * 60)
        lines.append(f"👤 用户档案: {user_info['name']}")
        lines.append("=" * 60)
        lines.append(f"")
        lines.append(f"📋 基本信息:")
        lines.append(f"   年龄: {user_info['age']} 岁")
        lines.append(f"   性别: {user_info['gender']}")
        lines.append(f"   偏好类型: {user_info['preferred_genres']}")
        lines.append(f"")
        lines.append(f"🎥 评分统计:")
        lines.append(f"   已评分电影数: {len(user_rated)}")
        
        if user_rated:
            ratings = [r['rating'] for r in user_rated]
            lines.append(f"   平均评分: {np.mean(ratings):.2f}")
            lines.append(f"   最高评分: {max(ratings)}")
            lines.append(f"   最低评分: {min(ratings)}")
            
            genre_counts = defaultdict(int)
            for rated in user_rated:
                if rated['rating'] >= 4:
                    movie = self.movie_id_to_info.get(rated['movie_id'])
                    if movie:
                        for genre in movie['genre'].split(','):
                            genre_counts[genre.strip()] += 1
            
            if genre_counts:
                top_genres = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:3]
                lines.append(f"")
                lines.append(f"❤️  最喜欢的类型 (高分电影):")
                for genre, count in top_genres:
                    lines.append(f"   • {genre}: {count} 部")
            
            high_rated = [(r['movie_id'], r['rating']) for r in user_rated if r['rating'] >= 4]
            if high_rated:
                high_rated.sort(key=lambda x: x[1], reverse=True)
                lines.append(f"")
                lines.append(f"⭐ 最喜欢的电影 (Top 5):")
                for movie_id, rating in high_rated[:5]:
                    movie = self.movie_id_to_info.get(movie_id)
                    if movie:
                        lines.append(f"   • 《{movie['title']}》- {rating} 分")
        
        lines.append(f"")
        lines.append("=" * 60)
        
        return "\n".join(lines)


import pandas as pd

def main():
    from data_generator import load_data
    from preprocessor import DataPreprocessor
    from recommendation_model import HybridRecommender
    
    print('测试推荐解释器...')
    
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
    
    model = HybridRecommender(n_neighbors=10)
    model.fit(data)
    
    explainer = RecommendationExplainer(model, movies_df, users_df, ratings_df)
    
    test_user_id = 1
    
    print("\n" + "=" * 60)
    print("用户档案示例")
    print("=" * 60)
    print(explainer.show_user_profile(test_user_id))
    
    print("\n" + "=" * 60)
    print("生成推荐及解释...")
    print("=" * 60)
    
    recommendations = model.recommend_for_user(test_user_id, n_recommendations=3)
    
    for movie_id, predicted_rating in recommendations:
        explanation = explainer.explain_recommendation(test_user_id, movie_id, predicted_rating)
        formatted = explainer.format_explanation(explanation, show_details=True)
        print(formatted)
        print()


if __name__ == '__main__':
    main()

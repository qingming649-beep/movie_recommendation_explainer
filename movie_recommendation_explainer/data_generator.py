import pandas as pd
import numpy as np
import random
from datetime import datetime

GENRES = [
    '动作', '冒险', '动画', '喜剧', '犯罪', '纪录片', '剧情',
    '家庭', '奇幻', '历史', '恐怖', '音乐', '悬疑', '爱情',
    '科幻', '运动', '惊悚', '战争', '西部'
]

DIRECTORS = [
    'Christopher Nolan', 'Steven Spielberg', 'James Cameron', 'Martin Scorsese',
    'Alfred Hitchcock', 'Stanley Kubrick', 'Woody Allen', 'Clint Eastwood',
    'Tim Burton', 'Quentin Tarantino', 'Francis Ford Coppola', 'Ridley Scott',
    'Ron Howard', 'Robert Zemeckis', 'Peter Jackson', 'David Fincher',
    'Christopher Nolan', 'Steven Soderbergh', 'Sam Mendes', 'Ang Lee',
    '张艺谋', '陈凯歌', '李安', '王家卫', '姜文', '冯小刚',
    '徐克', '周星驰', '吴宇森', '杜琪峰'
]

TAGS = [
    '经典', '烧脑', '感人', '励志', '幽默', '紧张', '浪漫', '恐怖',
    '治愈', '热血', '深度', '轻松', '悬疑', '动作戏', '视觉特效',
    '音乐好听', '剧情紧凑', '演员出色', '导演风格', '小众佳作',
    '合家欢', '成人向', '女性视角', '男性向', '社会议题', '历史感'
]

USERS = [
    'Alice', 'Bob', 'Charlie', 'Diana', 'Eve', 'Frank', 'Grace', 'Henry',
    'Ivy', 'Jack', 'Kate', 'Leo', 'Mia', 'Noah', 'Olivia', 'Paul',
    'Queen', 'Ryan', 'Sophia', 'Tom', 'Uma', 'Victor', 'Wendy', 'Xavier',
    'Yvonne', 'Zack', 'Amy', 'Brian', 'Catherine', 'David', 'Emma',
    'George', 'Hannah', 'Isaac', 'Julia', 'Kevin', 'Lily', 'Michael'
]

MOVIE_TEMPLATES = [
    ('星际穿越', '科幻', 'Christopher Nolan', 2014, ['烧脑', '视觉特效', '深度']),
    ('盗梦空间', '科幻', 'Christopher Nolan', 2010, ['烧脑', '悬疑', '视觉特效']),
    ('泰坦尼克号', '爱情', 'James Cameron', 1997, ['经典', '感人', '浪漫']),
    ('阿凡达', '科幻', 'James Cameron', 2009, ['视觉特效', '冒险', '经典']),
    ('肖申克的救赎', '剧情', 'Frank Darabont', 1994, ['经典', '励志', '深度']),
    ('阿甘正传', '剧情', 'Robert Zemeckis', 1994, ['经典', '励志', '感人']),
    ('楚门的世界', '剧情', 'Peter Weir', 1998, ['烧脑', '深度', '经典']),
    ('黑客帝国', '科幻', 'Lana Wachowski', 1999, ['烧脑', '动作戏', '视觉特效']),
    ('无间道', '犯罪', '刘伟强', 2002, ['悬疑', '紧张', '经典']),
    ('霸王别姬', '剧情', '陈凯歌', 1993, ['经典', '深度', '历史感']),
    ('活着', '剧情', '张艺谋', 1994, ['经典', '感人', '社会议题']),
    ('让子弹飞', '喜剧', '姜文', 2010, ['幽默', '黑色幽默', '经典']),
    ('功夫', '动作', '周星驰', 2004, ['幽默', '动作戏', '经典']),
    ('大话西游', '喜剧', '刘镇伟', 1995, ['经典', '浪漫', '幽默']),
    ('英雄本色', '动作', '吴宇森', 1986, ['经典', '热血', '动作戏']),
    ('重庆森林', '爱情', '王家卫', 1994, ['文艺', '浪漫', '小众佳作']),
    ('花样年华', '爱情', '王家卫', 2000, ['文艺', '浪漫', '视觉特效']),
    ('卧虎藏龙', '动作', '李安', 2000, ['经典', '动作戏', '视觉特效']),
    ('少年派的奇幻漂流', '奇幻', 'Ang Lee', 2012, ['视觉特效', '深度', '冒险']),
    ('疯狂动物城', '动画', 'Byron Howard', 2016, ['合家欢', '幽默', '社会议题']),
    ('寻梦环游记', '动画', 'Lee Unkrich', 2017, ['感人', '合家欢', '音乐好听']),
    ('心灵奇旅', '动画', 'Pete Docter', 2020, ['治愈', '深度', '合家欢']),
    ('蜘蛛侠：平行宇宙', '动画', 'Bob Persichetti', 2018, ['视觉特效', '动作戏', '热血']),
    ('冰雪奇缘', '动画', 'Chris Buck', 2013, ['合家欢', '音乐好听', '女性视角']),
    ('哪吒之魔童降世', '动画', '杨宇', 2019, ['视觉特效', '热血', '合家欢']),
    ('流浪地球', '科幻', '郭帆', 2019, ['视觉特效', '科幻', '热血']),
    ('长津湖', '战争', '陈凯歌', 2021, ['历史感', '热血', '感人']),
    ('我不是药神', '剧情', '文牧野', 2018, ['社会议题', '感人', '深度']),
    ('唐人街探案', '喜剧', '陈思诚', 2015, ['幽默', '悬疑', '紧张']),
    ('你好，李焕英', '喜剧', '贾玲', 2021, ['感人', '幽默', '女性视角']),
    ('战狼2', '动作', '吴京', 2017, ['热血', '动作戏', '主旋律']),
    ('复仇者联盟', '科幻', 'Joss Whedon', 2012, ['动作戏', '视觉特效', '热血']),
    ('钢铁侠', '科幻', 'Jon Favreau', 2008, ['动作戏', '幽默', '视觉特效']),
    ('黑暗骑士', '动作', 'Christopher Nolan', 2008, ['经典', '深度', '动作戏']),
    ('侏罗纪公园', '科幻', 'Steven Spielberg', 1993, ['经典', '视觉特效', '冒险']),
    ('辛德勒的名单', '历史', 'Steven Spielberg', 1993, ['经典', '历史感', '感人']),
    ('拯救大兵瑞恩', '战争', 'Steven Spielberg', 1998, ['战争', '真实', '感人']),
    ('哈利·波特与魔法石', '奇幻', 'Chris Columbus', 2001, ['奇幻', '合家欢', '经典']),
    ('指环王：护戒使者', '奇幻', 'Peter Jackson', 2001, ['经典', '视觉特效', '冒险']),
    ('加勒比海盗', '冒险', 'Gore Verbinski', 2003, ['冒险', '幽默', '经典']),
    ('速度与激情', '动作', 'Rob Cohen', 2001, ['动作戏', '热血', '赛车']),
    ('碟中谍', '动作', 'Brian De Palma', 1996, ['动作戏', '紧张', '间谍']),
    ('007：无暇赴死', '动作', 'Cary Joji Fukunaga', 2021, ['动作戏', '间谍', '经典']),
    ('教父', '犯罪', 'Francis Ford Coppola', 1972, ['经典', '深度', '黑帮']),
    ('低俗小说', '犯罪', 'Quentin Tarantino', 1994, ['经典', '黑色幽默', '非线性']),
    ('杀死比尔', '动作', 'Quentin Tarantino', 2003, ['动作戏', '复仇', '视觉特效']),
    ('沉默的羔羊', '惊悚', 'Jonathan Demme', 1991, ['经典', '惊悚', '心理']),
    ('七宗罪', '惊悚', 'David Fincher', 1995, ['悬疑', '惊悚', '深度']),
    ('搏击俱乐部', '剧情', 'David Fincher', 1999, ['烧脑', '深度', '经典']),
    ('社交网络', '剧情', 'David Fincher', 2010, ['剧情', '真实事件', '励志']),
    ('荒野生存', '冒险', 'Sean Penn', 2007, ['冒险', '真实事件', '深度']),
    ('当幸福来敲门', '剧情', 'Gabriele Muccino', 2006, ['励志', '感人', '真实事件']),
    ('美丽心灵', '剧情', 'Ron Howard', 2001, ['励志', '真实事件', '烧脑']),
    ('绿皮书', '剧情', 'Peter Farrelly', 2018, ['真实事件', '感人', '幽默']),
    ('寄生虫', '剧情', '奉俊昊', 2019, ['社会议题', '悬疑', '黑色幽默']),
    ('釜山行', '惊悚', '延相昊', 2016, ['丧尸', '紧张', '感人']),
    ('冰雪奇缘2', '动画', 'Chris Buck', 2019, ['音乐好听', '冒险', '女性视角']),
    ('疯狂动物城', '动画', 'Byron Howard', 2016, ['幽默', '社会议题', '合家欢']),
    ('寻梦环游记', '动画', 'Lee Unkrich', 2017, ['感人', '音乐好听', '合家欢']),
    ('心灵奇旅', '动画', 'Pete Docter', 2020, ['治愈', '深度', '合家欢']),
    ('哪吒之魔童降世', '动画', '杨宇', 2019, ['热血', '视觉特效', '合家欢']),
    ('姜子牙', '动画', '程腾', 2020, ['神话', '视觉特效', '深度']),
    ('白蛇：缘起', '动画', '黄家康', 2019, ['神话', '浪漫', '视觉特效']),
    ('罗小黑战记', '动画', 'MTJJ', 2019, ['治愈', '奇幻', '合家欢']),
    ('大护法', '动画', '不思凡', 2017, ['小众佳作', '深度', '黑暗']),
    ('大世界', '动画', '刘健', 2017, ['黑色幽默', '现实', '小众佳作'])
]


def generate_movies():
    movies = []
    for i, (title, genre, director, year, tags) in enumerate(MOVIE_TEMPLATES):
        movies.append({
            'movie_id': i + 1,
            'title': title,
            'genre': genre,
            'director': director,
            'year': year,
            'tags': ','.join(tags)
        })
    return pd.DataFrame(movies)


def generate_users():
    users = []
    for i, name in enumerate(USERS):
        preferred_genres = random.sample(GENRES, k=random.randint(2, 5))
        users.append({
            'user_id': i + 1,
            'name': name,
            'age': random.randint(18, 60),
            'gender': random.choice(['男', '女']),
            'preferred_genres': ','.join(preferred_genres)
        })
    return pd.DataFrame(users)


def generate_ratings(movies_df, users_df, ratings_per_user=20):
    ratings = []
    movie_ids = movies_df['movie_id'].tolist()
    
    genre_to_movies = {}
    for _, movie in movies_df.iterrows():
        if movie['genre'] not in genre_to_movies:
            genre_to_movies[movie['genre']] = []
        genre_to_movies[movie['genre']].append(movie['movie_id'])
    
    for _, user in users_df.iterrows():
        user_id = user['user_id']
        preferred_genres = user['preferred_genres'].split(',')
        
        rated_movies = set()
        num_ratings = min(ratings_per_user, len(movie_ids))
        
        while len(rated_movies) < num_ratings:
            if random.random() < 0.7 and preferred_genres:
                genre = random.choice(preferred_genres)
                if genre in genre_to_movies:
                    genre_movies = [m for m in genre_to_movies[genre] if m not in rated_movies]
                    if genre_movies:
                        movie_id = random.choice(genre_movies)
                        rating = random.randint(4, 5)
                    else:
                        available_movies = [m for m in movie_ids if m not in rated_movies]
                        if not available_movies:
                            break
                        movie_id = random.choice(available_movies)
                        rating = random.randint(2, 4)
                else:
                    available_movies = [m for m in movie_ids if m not in rated_movies]
                    if not available_movies:
                        break
                    movie_id = random.choice(available_movies)
                    rating = random.randint(2, 4)
            else:
                available_movies = [m for m in movie_ids if m not in rated_movies]
                if not available_movies:
                    break
                movie_id = random.choice(available_movies)
                rating = random.randint(1, 5)
            
            if movie_id not in rated_movies:
                ratings.append({
                    'user_id': user_id,
                    'movie_id': movie_id,
                    'rating': rating,
                    'timestamp': datetime(2020, random.randint(1, 12), 
                                         random.randint(1, 28), random.randint(0, 23),
                                         random.randint(0, 59)).strftime('%Y-%m-%d %H:%M:%S')
                })
                rated_movies.add(movie_id)
    
    return pd.DataFrame(ratings)


def save_data(movies_df, users_df, ratings_df, output_dir='.'):
    movies_df.to_csv(f'{output_dir}/movies.csv', index=False, encoding='utf-8-sig')
    users_df.to_csv(f'{output_dir}/users.csv', index=False, encoding='utf-8-sig')
    ratings_df.to_csv(f'{output_dir}/ratings.csv', index=False, encoding='utf-8-sig')
    print(f'数据已保存到 {output_dir}')
    print(f'电影数: {len(movies_df)}')
    print(f'用户数: {len(users_df)}')
    print(f'评分数: {len(ratings_df)}')


def load_data(input_dir='.'):
    movies_df = pd.read_csv(f'{input_dir}/movies.csv', encoding='utf-8-sig')
    users_df = pd.read_csv(f'{input_dir}/users.csv', encoding='utf-8-sig')
    ratings_df = pd.read_csv(f'{input_dir}/ratings.csv', encoding='utf-8-sig')
    return movies_df, users_df, ratings_df


def main():
    print('正在生成模拟数据...')
    movies_df = generate_movies()
    users_df = generate_users()
    ratings_df = generate_ratings(movies_df, users_df)
    save_data(movies_df, users_df, ratings_df)
    print('\n数据生成完成!')
    
    print('\n示例电影数据:')
    print(movies_df.head())
    
    print('\n示例用户数据:')
    print(users_df.head())
    
    print('\n示例评分数据:')
    print(ratings_df.head())


if __name__ == '__main__':
    main()

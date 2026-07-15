import pygame, random, time, os, sys
from pygame.locals import *
from images import *

script_dir = os.path.dirname(os.path.abspath(__file__))

def get_path(filename, subdir=""):
    if subdir:
        return os.path.join(script_dir, subdir, filename)
    return os.path.join(script_dir, filename)
# Required constants
x = 0
y = 0
width = 800
height = 800
position = 365
bgcolour = (255,255,0)

# 距离-速度比例系数（可调）
# 值越大，障碍物越近时速度越慢
# 设置为较大值实现最大减速效果
DISTANCE_SPEED_COEFFICIENT = 5.0

# 玩家位置常量
PLAYER_Y = 500
PLAYER_WIDTH = 70
PLAYER_HEIGHT = 140

# 障碍物位置常量
OBSTACLE_LANES = [115, 365, 615]  # 三条车道的x坐标
OBSTACLE_HEIGHT_CAR = 240
OBSTACLE_HEIGHT_TREE = 408

def calculate_distance_to_obstacle(player_pos, obstacle_x, obstacle_y):
    """
    计算玩家与障碍物之间的距离
    :param player_pos: 玩家所在车道索引 (0, 1, 2)
    :param obstacle_x: 障碍物x坐标
    :param obstacle_y: 障碍物y坐标
    :return: 距离值（像素）
    """
    player_center_x = OBSTACLE_LANES[player_pos] + PLAYER_WIDTH // 2
    obstacle_center_x = obstacle_x + 60  # 障碍物宽度约120
    
    # 只有在同一车道上才计算距离
    if abs(player_center_x - obstacle_center_x) > 150:
        return float('inf')  # 不同车道，距离无穷大
    
    # 计算纵向距离
    player_bottom_y = PLAYER_Y + PLAYER_HEIGHT
    obstacle_top_y = obstacle_y
    
    distance = player_bottom_y - obstacle_top_y
    return max(0, distance)

def get_adjusted_speed(base_speed, player_pos, obstacle_x, obstacle_y, min_speed=1, max_speed=60):
    """
    根据障碍物距离调整速度，距离越近速度越慢
    :param base_speed: 基础速度
    :param player_pos: 玩家所在车道位置
    :param obstacle_x: 障碍物x坐标
    :param obstacle_y: 障碍物y坐标
    :param min_speed: 最小速度（默认1，几乎停止）
    :param max_speed: 最大速度
    :return: 调整后的速度
    """
    distance = calculate_distance_to_obstacle(player_pos, obstacle_x, obstacle_y)
    
    if distance == float('inf') or distance > 600:
        # 没有障碍物或障碍物很远（超过600像素），使用基础速度
        return base_speed
    
    # 使用指数衰减公式，让减速效果更明显
    # 距离越近，速度下降越快
    # DISTANCE_SPEED_COEFFICIENT 值越大，减速越明显
    max_distance = 600  # 有效距离范围
    decay_factor = (distance / max_distance) ** DISTANCE_SPEED_COEFFICIENT
    adjusted_speed = base_speed * decay_factor
    
    # 限制速度范围
    return max(min_speed, min(max_speed, adjusted_speed))

def get_lane_index(position):
    """
    根据玩家位置获取车道索引
    :param position: 玩家x坐标位置
    :return: 车道索引 (0, 1, 2)
    """
    for i, lane_pos in enumerate(OBSTACLE_LANES):
        if abs(position - lane_pos) < 100:
            return i
    return 1  # 默认中间车道

# Setting up the game screen
screen = pygame.display.set_mode((width,height))

cars = [car1,car2,car3,car4,car5,car6,car7,truck]
random_car = random.choice(cars)
trees = [tree,tree1,tree2]
random_tree = random.choice(trees)
random_tree2 = random.choice(trees[0:2])

pygame.init()
CLOCK = pygame.time.Clock()
pygame.display.set_caption("Road rage!!!")

# Defining some fonts
font = pygame.font.Font(None,40)
font1 = pygame.font.Font(None,30)
font2 = pygame.font.Font(None,25)
font3 = pygame.font.Font(None,70)
font4 = pygame.font.Font(None,40)

# Reading the stored high score from a file.
read=open(get_path("highscore.txt"),'r')
topScore = float(read.readline())
read.close()
# Initializing music.
pygame.mixer.init()
swish = pygame.mixer.Sound(get_path("swish.ogg", "soundfiles"))

# Function to create buttons on screen.
def buttons(xpos,ypos,colour,text,width,height):
    pygame.draw.rect(screen,colour,(xpos,ypos,width,height))
    msg = font.render(text,1,(0,0,0))
    screen.blit(msg,(xpos+25,ypos+12))
# Function to display the start screen.
def start():
    pygame.mixer.music.load(get_path("menumusic.mp3", "soundfiles"))
    pygame.mixer.music.play(-1)
    while(1):
        screen.blit(bgimage,(0,0))
        screen.blit(roadrage,(0,150))
        label = font.render("Press 'Enter' or click below to start.",1,(255,255,0))
        screen.blit(label,(130,470))
        buttons(270,530,(229,158,36),"LETS GO!!",200,60)
        mouse = pygame.mouse.get_pos()
        click = pygame.mouse.get_pressed()
        if(270 < mouse[0] < 470 and 530 < mouse[1] < 590):
            buttons(270,530,(220,160,220),"LETS GO!!",200,60)
            if click[0] == 1:
                return 1
        pygame.display.update()
        command = pygame.event.poll()
        if(command.type == pygame.KEYDOWN):
            if(command.key == pygame.K_RETURN):
                return 1
        if command.type == pygame.QUIT:
                pygame.quit()
                quit()
# Function to display game over screen.
def gameover():
        while(1):
            screen.blit(bgimage,(0,0))
            screen.blit(roadrage,(0,150))
            label = font3.render("GAME OVER",1,(255,255,0))
            screen.blit(label,(250,380))
            label2 = font4.render("PLAY AGAIN ???",1,(255,165,0))
            screen.blit(label2,(230,450))
            buttons(250,500,(0,150,0),"YES",100,50)
            buttons(420,500,(150,0,0),"QUIT",100,50)
            mouse = pygame.mouse.get_pos()
            click = pygame.mouse.get_pressed()
            if(250 < mouse[0] < 350 and 500 < mouse[1] < 550):
                buttons(250,500,(220,160,220),"YES",100,50)
                if click[0] == 1:
                    return 1
            if(420 < mouse[0] < 520 and 500 < mouse[1] < 550):
                buttons(420,500,(220,160,220),"QUIT",100,50)
                if click[0] == 1:
                    pygame.quit()
                    quit()
            pygame.display.update()
            command = pygame.event.poll()
            if command.type == pygame.QUIT:
                    pygame.quit()
                    quit()

start()
# Loop to initialize variables and restart game loop.
while(1):
    a = 0 # 'a' and 'b' are the variables that are being used to manipulate coordinates and to check for collisions.
    b = 0
    FPS_change = 0
    FPS = 40
    score = 0
    running = 1
    pygame.mixer.music.load(get_path("bgmusic.mp3", "soundfiles"))
    pygame.mixer.music.play(-1)
    position = 365
    obstacle_strategy = random.randint(0,6)
    
    # 基础障碍物速度
    base_tree_speed = 10
    base_car_speed = 15
    
    # Main game loop.
    while (running):
        w = 0
        event = pygame.event.poll()
        if event.type == pygame.QUIT:
            pygame.quit()
            quit()
        screen.fill(bgcolour)
        if event.type == pygame.KEYDOWN:
            # Assigning keys for player movement.
                if event.key == pygame.K_RIGHT:
                    if position == 615:
                        pygame.mixer.Sound.play(swish)
                        position = 115
                    else:
                        pygame.mixer.Sound.play(swish)
                        position = position + 250
                if event.key == pygame.K_LEFT:
                    if position == 115:
                        pygame.mixer.Sound.play(swish)
                        position = 615
                    else:
                        pygame.mixer.Sound.play(swish)
                        position = position - 250
        # CONTINUOUS SCROLLING OF ROAD AND GRASS.
        rel_y = y%road.get_rect().height
        screen.blit(road,(200,rel_y - road.get_rect().height))
        if(rel_y < height):
            screen.blit(road, (200,rel_y))
        screen.blit(grass,(10,rel_y - grass.get_rect().height))
        if(rel_y < height):
            screen.blit(grass, (10,rel_y))
        screen.blit(grass,(515,rel_y - grass.get_rect().height))
        if(rel_y < height):
            screen.blit(grass, (515,rel_y))
        y += 10
        screen.blit(bike,(position,500))
        
        # 获取当前车道索引
        current_lane = get_lane_index(position)
        
        # 计算当前障碍物速度（根据距离调整）
        tree_speed = get_adjusted_speed(base_tree_speed, current_lane, 30, a-500)
        car_speed = get_adjusted_speed(base_car_speed, current_lane, 350, b-200)
        tree2_speed = get_adjusted_speed(base_tree_speed, current_lane, 550, a-500)
        
        # COLLISION CHECKS:
        if(obstacle_strategy == 0):
            screen.blit(random_tree,(30,a-500))
            a += tree_speed
            if(a > 1300):
                a = 0
                random_tree = random.choice(trees)
                obstacle_strategy = random.randint(0,6)
            if(position == 115 and a-500 == 200):
                pygame.mixer.music.load(get_path("accident.mp3", "soundfiles"))
                pygame.mixer.music.play(1)
                running = 0

        if(obstacle_strategy == 1):
            screen.blit(random_car,(350,a-200))
            car_speed_adj = get_adjusted_speed(base_car_speed, current_lane, 350, a-200)
            a += car_speed_adj
            if(a > 900):
                a = 0
                random_car = random.choice(cars)
                obstacle_strategy = random.randint(0,6)
            if(position == 365 and a-200 >= 310 and a-200 <= 550):
                pygame.mixer.music.load(get_path("accident.mp3", "soundfiles"))
                pygame.mixer.music.play(1)
                running = 0

        if(obstacle_strategy == 2):
            screen.blit(random_tree2,(550,a-500))
            tree2_speed_adj = get_adjusted_speed(base_tree_speed, current_lane, 550, a-500)
            a += tree2_speed_adj
            if(a > 1300):
                a = 0
                random_tree2 = random.choice(trees[0:2])
                obstacle_strategy = random.randint(0,6)
            if(position == 615 and a-500 == 200):
                pygame.mixer.music.load(get_path("accident.mp3", "soundfiles"))
                pygame.mixer.music.play(1)
                running = 0

        if(obstacle_strategy == 3):
            screen.blit(random_tree2,(550,a-500))
            screen.blit(random_tree,(30,a-500))
            tree_speed_adj = get_adjusted_speed(base_tree_speed, current_lane, 30, a-500)
            a += tree_speed_adj
            if(a > 1300):
                chek = 1
                a = 0
                random_tree = random.choice(trees)
                random_tree2 = random.choice(trees[0:2])
                obstacle_strategy = random.randint(0,6)
            if((position == 615 and a-500 == 200) or (position == 115 and a-500 == 200)):
                pygame.mixer.music.load(get_path("accident.mp3", "soundfiles"))
                pygame.mixer.music.play(1)
                running = 0

        if(obstacle_strategy == 4):
            screen.blit(random_car,(350,b-200))
            car_speed_adj = get_adjusted_speed(base_car_speed, current_lane, 350, b-200)
            b += car_speed_adj
            screen.blit(random_tree,(30,a-500))
            tree_speed_adj = get_adjusted_speed(base_tree_speed, current_lane, 30, a-500)
            a += tree_speed_adj
            if(a > 1300 and b > 900):
                a = 0
                b = 0
                random_tree = random.choice(trees)
                random_car = random.choice(cars)
                obstacle_strategy = random.randint(0,6)
            if((position == 365 and b-200 >= 310 and b-200 <= 550) or (position == 115 and a-500 == 200)):
                pygame.mixer.music.load(get_path("accident.mp3", "soundfiles"))
                pygame.mixer.music.play(1)
                running = 0

        if(obstacle_strategy == 5):
            screen.blit(random_car,(350,b-200))
            car_speed_adj = get_adjusted_speed(base_car_speed, current_lane, 350, b-200)
            b += car_speed_adj
            screen.blit(random_tree2,(550,a-500))
            tree2_speed_adj = get_adjusted_speed(base_tree_speed, current_lane, 550, a-500)
            a += tree2_speed_adj
            if(a > 1300 and b > 900):
                a = 0
                b = 0
                random_tree2 = random.choice(trees[0:2])
                random_car = random.choice(cars)
                obstacle_strategy = random.randint(0,6)
            if((position == 365 and b-200 >= 310 and b-200 <= 550) or (position == 615 and a-500 == 200)):
                pygame.mixer.music.load(get_path("accident.mp3", "soundfiles"))
                pygame.mixer.music.play(1)
                running = 0

        if(obstacle_strategy == 6):
            screen.blit(random_car,(350,b-200))
            car_speed_adj = get_adjusted_speed(base_car_speed, current_lane, 350, b-200)
            b += car_speed_adj
            screen.blit(random_tree,(30,a-500))
            screen.blit(random_tree2,(550,a-500))
            tree_speed_adj = get_adjusted_speed(base_tree_speed, current_lane, 30, a-500)
            a += tree_speed_adj
            if(a > 1300 and b > 900):
                a = 0
                b = 0
                random_tree = random.choice(trees)
                random_tree2 = random.choice(trees[0:2])
                random_car = random.choice(cars)
                obstacle_strategy = random.randint(0,6)
            if((position == 365 and b-200 >= 310 and b-200 <= 550) or ((position == 115 or position == 615) and a-500 == 200)):
                pygame.mixer.music.load(get_path("accident.mp3", "soundfiles"))
                pygame.mixer.music.play(1)
                running = 0
        # SCORE DISPLAY
        score += 0.1
        score_value = font.render("Score : "+str(score),1,(255,153,52))
        high_score = font.render("Top Score: "+str(topScore),1,(255,153,52))
        screen.blit(score_value,(10,10))
        screen.blit(high_score,(10,40))
        pygame.display.update()
        FPS_change += 1
        if(FPS_change%200 == 0):
            FPS += 5 # Increasing the speed of the game.
        CLOCK.tick(FPS)
        if score > topScore:
                Change=open(get_path("highscore.txt"),'w')
                Change.write(str(score))
                Change.close()
                topScore = score
    gameover()

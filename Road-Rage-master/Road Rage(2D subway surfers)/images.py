import pygame
import os

script_dir = os.path.dirname(os.path.abspath(__file__))

def load_image(filename):
    return pygame.image.load(os.path.join(script_dir, "pictures", filename))

road = load_image("road.png")
road = pygame.transform.scale(road,(400,800))
grass = load_image("grass.jpg")
grass = pygame.transform.scale(grass,(275,800))
#Player sprite
bike = load_image("bike1.png")
bike = pygame.transform.scale(bike,(70,140))
# Obstacles sprites
car1 = load_image("car1.png")
car1 = pygame.transform.scale(car1,(120,240))
car2 = load_image("car2.png")
car2 = pygame.transform.scale(car2,(120,240))
car3 = load_image("car3.png")
car3 = pygame.transform.scale(car3,(120,240))
car4 = load_image("car4.png")
car4 = pygame.transform.scale(car4,(120,240))
car5 = load_image("car5.png")
car5 = pygame.transform.scale(car5,(120,240))
car6 = load_image("car6.png")
car6 = pygame.transform.scale(car6,(120,240))
car7 = load_image("car7.png")
car7 = pygame.transform.scale(car7,(120,240))
truck = load_image("truck.png")
truck = pygame.transform.scale(truck,(120,240))
tree = load_image("tree.png")
tree = pygame.transform.scale(tree,(204,408))
tree1 = load_image("tree1.png")
tree1 = pygame.transform.scale(tree1,(204,408))
tree2 = load_image("tree2.png")
tree2 = pygame.transform.scale(tree2,(204,408))

bgimage = load_image("Background1.jpg")
roadrage = load_image("roadrage.png")
roadrage = pygame.transform.scale(roadrage,(800,300))

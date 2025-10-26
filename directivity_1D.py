# - フェーズ減少
# + フェーズ増加
# 灰色が対象者、矢印か mouse drag すると移動する
# 音楽入れてください

import numpy as np 
import math 
import pygame 
from scipy.special import j1
from pygame.locals import *
from objects import Transmitter

try:
    import cupy as xp 
    GPU = True
    print("using GPU")
except ImportError:
    xp = np 
    GPU = False 
    print("using CPU")

SONG_FILE = "rain.mp3" #音楽入れてください
pygame.mixer.init()

f = 40000
D = 0.01 
c = 343.0
num_trans = 6 #送信機の数
PHASE_STEP = np.deg2rad(18)

omega = 2 * math.pi * f 
wavelength = c / f 
k = 2 * math.pi/wavelength 

PIXELS_PER_CM = 20.0
PIXELS_PER_METER = PIXELS_PER_CM * 100.0

pygame.init()
WIDTH, HEIGHT = 800, 600
FPS = 30
screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
clock = pygame.time.Clock()

LISTENER_SPEED = 5
listener = {
    'x' : WIDTH/2,
    'y': HEIGHT/2,
    'r': 20
}

running = True
t = 0.0 
dt = 1.0/FPS

def create_grid(width, height):
    x = xp.linspace(0, width-1, width)
    y = xp.linspace(0, height-1, height)
    xx, yy = xp.meshgrid(x, y)

    world_x_meters = (xx - width/2) / PIXELS_PER_METER
    world_y_meters = (yy) / PIXELS_PER_METER

    return world_x_meters, world_y_meters

xx, yy = create_grid(WIDTH, HEIGHT)
num_trans = 6
spacing = 0.004
transmitters = []

total_width = spacing*(num_trans-1)
start_x = -total_width / 2.0
for i in range(num_trans):
    x_pos = start_x + i*spacing
    y_pos = 0.01
    tr = Transmitter(pos=(x_pos, y_pos))
    transmitters.append(tr)

NORMALIZATION_AMP = 5.0
MAX_LISTENER_AMP = NORMALIZATION_AMP * math.sqrt(len(transmitters))
dragging = False

try:
    pygame.mixer.music.load(SONG_FILE)
    pygame.mixer.music.play(-1)
    pygame.mixer.music.set_volume(0.0)
    print(f"Playing: {SONG_FILE}")
except pygame.error as e:
    print("Can't load music file")
    pygame.mixer.music.stop()

try:
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False 
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False 
                elif event.unicode == "+":
                    for i, tran in enumerate(transmitters):
                        tran.phase += PHASE_STEP * (i+1)
                elif event.unicode == "-":
                    for i, tran in enumerate(transmitters):
                        tran.phase -= PHASE_STEP * (i+1)
                
            elif event.type == pygame.VIDEORESIZE:
                WIDTH, HEIGHT = event.size 
                screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
                xx, yy = create_grid(WIDTH, HEIGHT)
                listener['x'] = WIDTH // 2
                listener['y'] = HEIGHT // 2
            elif event.type == MOUSEBUTTONDOWN:
                mx, my = event.pos 
                dx = mx - listener['x']
                dy = my - listener['y']
                if dx * dx + dy * dy <= listener['r']**2:
                    dragging = True
            elif event.type == MOUSEBUTTONUP:
                dragging = False

        if dragging: 
            mx, my = pygame.mouse.get_pos()
            listener['x'], listener['y'] = mx, my
        keys = pygame.key.get_pressed()
        if keys[K_LEFT]:
            listener['x'] -= LISTENER_SPEED
        if keys[K_RIGHT]:
            listener['x'] += LISTENER_SPEED
        if keys[K_UP]:
            listener['y'] -= LISTENER_SPEED
        if keys[K_DOWN]:
            listener['y'] += LISTENER_SPEED
        listener['x'] = max(listener['r'], min(WIDTH - listener['r'], listener['x']))
        listener['y'] = max(listener['r'], min(HEIGHT - listener['r'], listener['y']))

        listener_wx = (listener['x'] - WIDTH/2)/PIXELS_PER_METER
        listener_wy = (listener['y']) / PIXELS_PER_METER
        total_complex_pressure = 0j
        for tran in transmitters:
            rel_x = float(listener_wx - tran.pos[0])
            rel_y = float(listener_wy - tran.pos[1])
            if rel_y < 0:
                continue

            radius = math.hypot(rel_x, rel_y)
            if radius == 0.0: radius = 1e-9

            theta = math.atan2(rel_x, rel_y)
            arg_x = 0.5 * tran.k * tran.D * math.sin(theta)

            if abs(arg_x) < 1e-12:
                p_directivity = 1.0
            else:
                p_directivity = float((2.0 * j1(arg_x)) / arg_x)

            attenuation = 1.0 / (math.sqrt(radius) + 0.1)
            attenuation = min(attenuation, NORMALIZATION_AMP)

            A = p_directivity * attenuation
            phase_angle = -tran.k * radius + tran.phase
            complex_pressure = A * complex(math.cos(phase_angle), math.sin(phase_angle))
            total_complex_pressure += complex_pressure

        final_amp = abs(total_complex_pressure)
        normalized_amplitude = final_amp / MAX_LISTENER_AMP
        volume = normalized_amplitude
        volume = max(0.0, min(1.0, float(volume)))  

        pygame.mixer.music.set_volume(volume)

        total_pressure_field = xp.zeros_like(xx)
        for tran in transmitters:
            rel_x = xx - tran.pos[0]
            rel_y = yy - tran.pos[1]

            radius = xp.sqrt(rel_x**2+rel_y**2)
            theta = xp.arctan2(rel_x, rel_y)

            mask = (rel_y>=0).astype(xp.float32) #1 forward wave, 0 backward wave

            radius[radius==0] = 1e-9 # avoid 0
            arg_x = 0.5 * tran.k * tran.D * xp.sin(theta)
            p_directivity = xp.ones_like(arg_x)
            non_zero_mask = (arg_x != 0)
            p_directivity[non_zero_mask] = (2*j1(arg_x[non_zero_mask]) / arg_x[non_zero_mask])

            wave = xp.cos(tran.k * radius - tran.omega*t + tran.phase)
            attenuation = 1.0 / (xp.sqrt(radius)+0.1)
            attenuation = xp.clip(attenuation, 0, NORMALIZATION_AMP)

            total_pressure_field += p_directivity * wave * attenuation * mask

        norm_pressure = total_pressure_field / (NORMALIZATION_AMP * math.sqrt(len(transmitters)))

        red = 255 * xp.clip(norm_pressure, 0, 1) #>1
        blue = 255 * xp.clip(-norm_pressure, 0, 1) #0<
        green = xp.zeros_like(red) # =0

        rgb_field = xp.stack([red, green, blue], axis=-1).astype(np.uint8)
        
        if GPU:
            rgb_field = rgb_field.get() #gpu -> cpu
        
        surface = pygame.surfarray.make_surface(np.transpose(rgb_field, (1, 0, 2)))
        screen.blit(surface, (0, 0))
        for tran in transmitters:
            tran_x = tran.pos[0] * PIXELS_PER_METER + WIDTH/2
            tran_y = tran.pos[1] * PIXELS_PER_METER
            tran_width = tran.D * PIXELS_PER_METER

            transmitter_rect = pygame.Rect(
                tran_x-tran_width/2,
                tran_y - 10,
                tran_width,
                10
            )
            pygame.draw.rect(screen, (150, 150, 150), transmitter_rect)
        pygame.draw.circle(screen, (128,128,128), (int(listener['x']), int(listener['y'])), listener['r'])
        pygame.display.flip()
        t += dt 
        clock.tick(FPS)

finally:
    pygame.quit()
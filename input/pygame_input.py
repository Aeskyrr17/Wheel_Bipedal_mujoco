import pygame
import numpy as np
import time

from model.types import Command


class PygameInput:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((420, 220))
        pygame.display.set_caption("Wheel Biped Control - focus here")
        self.font = pygame.font.SysFont(None, 26)
        self.command = Command()
        self.last_update_time = time.perf_counter()
        self.forward_speed = 1.0
        self.yaw_target_rate = 2.0

    def update(self, close_callback):
        now = time.perf_counter()
        dt = now - self.last_update_time
        self.last_update_time = now
        if dt < 0.0:
            dt = 0.0
        if dt > 0.05:
            dt = 0.05

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                close_callback()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.command.paused = not self.command.paused
                elif event.key == pygame.K_RETURN:
                    self.command.ground_detection_enabled = not self.command.ground_detection_enabled
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    self.command.leg_length = float(np.clip(self.command.leg_length+0.01, 0.09, 0.17))
                elif event.key == pygame.K_MINUS:
                    self.command.leg_length = float(np.clip(self.command.leg_length-0.01, 0.09, 0.17))
                elif event.key == pygame.K_r:
                    self.command.yaw_position = 0.0
                elif event.key in (pygame.K_LSHIFT, pygame.K_RSHIFT):
                    self.command.spin = not self.command.spin

        keys = pygame.key.get_pressed()
        self.command.velocity = self.forward_speed if keys[pygame.K_UP] else -self.forward_speed if keys[pygame.K_DOWN] else 0.0
        if keys[pygame.K_LEFT]:
            self.command.yaw_position += self.yaw_target_rate * dt
        elif keys[pygame.K_RIGHT]:
            self.command.yaw_position -= self.yaw_target_rate * dt
        self.command.jump = keys[pygame.K_j]

        self.screen.fill((30, 30, 30))
        lines = [f"velocity: {self.command.velocity:+.2f} m/s",
                 f"yaw target: {self.command.yaw_position:+.2f} rad",
                 f"leg length: {self.command.leg_length:.2f} m",
                 f"spin: {self.command.spin}  jump: {self.command.jump}",
                 f"paused: {self.command.paused}"]
        for index, value in enumerate(lines):
            self.screen.blit(self.font.render(value, True, "white"), (20, 16+36*index))
        pygame.display.flip()
        return self.command

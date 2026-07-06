import pygame
import numpy as np

from model.types import Command


class PygameInput:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((420, 220))
        pygame.display.set_caption("Wheel Biped Control - focus here")
        self.font = pygame.font.SysFont(None, 26)
        self.command = Command()

    def update(self, close_callback):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                close_callback()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.command.paused = not self.command.paused
                elif event.key == pygame.K_RETURN:
                    self.command.ground_detection_enabled = not self.command.ground_detection_enabled
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    self.command.leg_length = float(np.clip(self.command.leg_length+0.01, 0.10, 0.14))
                elif event.key == pygame.K_MINUS:
                    self.command.leg_length = float(np.clip(self.command.leg_length-0.01, 0.10, 0.14))
        keys = pygame.key.get_pressed()
        self.command.velocity = 0.6 if keys[pygame.K_UP] else -0.6 if keys[pygame.K_DOWN] else 0.0
        self.command.yaw_rate = 2.0 if keys[pygame.K_LEFT] else -2.0 if keys[pygame.K_RIGHT] else 0.0
        self.screen.fill((30, 30, 30))
        lines = [f"velocity: {self.command.velocity:+.2f} m/s",
                 f"yaw rate: {self.command.yaw_rate:+.2f} rad/s",
                 f"leg length: {self.command.leg_length:.2f} m",
                 f"paused: {self.command.paused}"]
        for index, value in enumerate(lines):
            self.screen.blit(self.font.render(value, True, "white"), (20, 20+42*index))
        pygame.display.flip()
        return self.command


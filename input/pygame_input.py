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
        self.cmd = Command()
        self.last_update_time = time.perf_counter()
        self.forward_speed = 1.0
        self.yaw_target_rate = 1.0

    def update(self, close_callback):
        now = time.perf_counter()
        dt = now - self.last_update_time
        self.last_update_time = now
        if dt < 0.0:
            dt = 0.0
        if dt > 0.05:
            dt = 0.05

        self.cmd.jump = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                close_callback()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.cmd.paused = not self.cmd.paused
                elif event.key == pygame.K_RETURN:
                    self.cmd.ground_detection_enabled = not self.cmd.ground_detection_enabled
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    self.cmd.leg_length = float(np.clip(self.cmd.leg_length+0.01, 0.09, 0.17))
                elif event.key == pygame.K_MINUS:
                    self.cmd.leg_length = float(np.clip(self.cmd.leg_length-0.01, 0.09, 0.17))
                elif event.key in (pygame.K_LSHIFT, pygame.K_RSHIFT):
                    self.cmd.spin = not self.cmd.spin
                elif event.key == pygame.K_j:
                    self.cmd.jump = True

        keys = pygame.key.get_pressed()
        self.cmd.velocity = self.forward_speed if keys[pygame.K_UP] else -self.forward_speed if keys[pygame.K_DOWN] else 0.0
        self.cmd.dyaw = 0.0
        if keys[pygame.K_LEFT]:
            self.cmd.dyaw = self.yaw_target_rate
        elif keys[pygame.K_RIGHT]:
            self.cmd.dyaw = -self.yaw_target_rate
        self.screen.fill((30, 30, 30))
        lines = [f"velocity: {self.cmd.velocity:+.2f} m/s",
                 f"dyaw target: {self.cmd.dyaw:+.2f} rad/s",
                 f"leg length: {self.cmd.leg_length:.2f} m",
                 f"spin: {self.cmd.spin}  jump: {self.cmd.jump}",
                 f"paused: {self.cmd.paused}"]
        for index, value in enumerate(lines):
            self.screen.blit(self.font.render(value, True, "white"), (20, 16+36*index))
        pygame.display.flip()
        return self.cmd

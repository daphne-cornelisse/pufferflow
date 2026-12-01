// Offline I-24/WOMD calibration. The fitted labels and both replays share
// the production integrator. Actor input is eight planar arrays from a map.
#include "../simulation.h"
#include "offline.h"

typedef struct { float accel, steer; } Command;
typedef struct { float x,y; } Point;

static float speed(ReplayPose p) {
    return p.vx*cosf(p.heading)+p.vy*sinf(p.heading);
}

static Command raw_command(ReplayPose p, ReplayPose q, float wb) {
    float v=speed(q);
    float steer=fabsf(v)<1e-3f ? 0 : atan2f(normalize_heading(q.heading-p.heading)*wb, v*.1f);
    return (Command){(v-speed(p))*10,steer};
}

static Point smooth(const Entity *e,int t,int begin,int end) {
    // Keep segment endpoints fixed; shorten the symmetric kernel near them.
    int r=t-begin<end-t?t-begin:end-t;
    if (r>2) r=2;
    const int weights[3][5]={{1},{1,2,1},{1,4,6,4,1}};
    Point p={0};
    int total=0;
    for(int k=-r;k<=r;k++) {
        int w=weights[r][r+k];
        p.x+=w*e->traj_x[t+k]; p.y+=w*e->traj_y[t+k]; total+=w;
    }
    return (Point){p.x/total,p.y/total};
}

static Command fit(ReplayPose p,const Point *points,int remaining,float wb,float amax) {
    int n=remaining<4?remaining:4;
    float c=cosf(p.heading),s=sinf(p.heading),long_sum=0,time_sq=0,lateral[4];
    for(int k=0;k<n;k++) {
        float dt=.1f*(k+1), dx=points[k].x-p.x,dy=points[k].y-p.y;
        long_sum+=dt*(dx*c+dy*s);
        time_sq+=dt*dt;
        lateral[k]=dy*c-dx*s;
    }
    float v0=speed(p), accel=clip((long_sum/time_sq-v0)*10,-amax,amax);
    float v=clip(v0+.1f*accel,-DYN_SPEED_MAX,DYN_SPEED_MAX);
    float sum=0,sq=0;
    for(int k=0;k<n;k++) {
        float dist=v*.1f*(k+1);
        // Linearized bicycle center displacement per unit tan(steer).
        float jac=.5f*dist*(1+dist/wb);
        sum+=jac*lateral[k]; sq+=jac*jac;
    }
    return (Command){accel,atanf(sum/(sq+.01f))};
}

static float quantize(float value,float limit,int bins) {
    int bin=(int)floorf((value+limit)*(bins-1)/(2*limit)+.5f);
    return (2.f*bin/(bins-1)-1)*limit;
}

// Returned errors are sums against original XY. Output columns at t are
// fitted state at t and the frozen command for t -> t+1 (NaN at segment ends).
__attribute__((visibility("default"))) int replay_vehicle(int n,const float *fields,float length,float amax,float smax,
                   int fitted,float *out,double *errors) {
    Entity e={.traj_x=(float*)fields,.traj_y=(float*)fields+n,.traj_vx=(float*)fields+3*n,
              .traj_vy=(float*)fields+4*n,.traj_heading=(float*)fields+6*n,.length=length};
    const int *valid=(const int*)(fields+7*n);
    float wb=bicycle_wheelbase(length);
    Point *points=fitted?calloc(n,sizeof(Point)):NULL;
    Command *cmd=calloc(n,sizeof(Command));
    if(!cmd || (fitted && !points)) {free(cmd); free(points);return -1;}
    int count=0;
    for(int begin=0;begin<n;) {
        if(!valid[begin]) {begin++;continue;}
        int end=begin;
        while(end+1<n && valid[end+1]) end++;
        if(fitted) for(int t=begin;t<=end;t++) points[t]=fitted==1?smooth(&e,t,begin,end):(Point){e.traj_x[t],e.traj_y[t]};
        ReplayPose p=logged_pose(&e,begin);
        for(int t=begin;t<end;t++) {
            Command u=fitted?fit(p,points+t+1,end-t,wb,amax):
                             raw_command(logged_pose(&e,t),logged_pose(&e,t+1),wb);
            cmd[t]=(Command){clip(u.accel,-amax,amax),clip(u.steer,-smax,smax)};
            if(fitted) offline_advance(&p,length,cmd[t].accel,cmd[t].steer,.1f);
        }
        // Separate scoring pass: no access to future positions during stepping.
        ReplayPose cont=logged_pose(&e,begin),disc=cont;
        for(int t=begin;t<=end;t++) {
            if(out) {
                float *row=out+7*t;
                row[0]=cont.x;row[1]=cont.y;row[2]=cont.heading;row[3]=cont.vx;row[4]=cont.vy;
                row[5]=t==end?NAN:cmd[t].accel;row[6]=t==end?NAN:cmd[t].steer;
            }
            if(t==end) break;
            Command u=cmd[t];
            offline_advance(&cont,length,u.accel,u.steer,.1f);
            offline_advance(&disc,length,quantize(u.accel,amax,NUM_ACCEL_BINS),
                            quantize(u.steer,smax,NUM_STEER_BINS),.1f);
            errors[0]+=hypot(cont.x-e.traj_x[t+1],cont.y-e.traj_y[t+1]);
            errors[1]+=hypot(disc.x-e.traj_x[t+1],disc.y-e.traj_y[t+1]);
            count++;
        }
        begin=end+1;
    }
    free(points);free(cmd);
    return count;
}

__attribute__((visibility("default"))) void drive_action_grid(float *grid) {
    init_action_space();
    memcpy(grid,ACCELERATION_VALUES,sizeof(ACCELERATION_VALUES));
    memcpy(grid+NUM_ACCEL_BINS,STEERING_VALUES,sizeof(STEERING_VALUES));
}
